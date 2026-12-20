"""Token-exact Qwen4-35B-A3B rollout generation against SGLang ``/generate`` servers.

Same protocol as ``muse.data.rollouts`` (client-side rendering, turn-by-turn multi-turn generation, resumable
JSONL output) with Qwen4's reference chat encoding (``trust_remote_code``; ``reasoning_effort`` in
xhigh/high/low/off; the generation prompt ends with ``<think>``) and its stop ids ``<|im_end|>`` /
``<|endoftext|>``. Muse-era ``effort`` labels map to Qwen4 levels (``medium -> high``); ``--effort-mix``
reassigns efforts deterministically per row id instead.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
from typing import Optional

from muse.data.rollouts import Pool

IM_END = 248046
END_OF_TEXT = 248044
THINK_CLOSE = 248069
STOP_TOKEN_IDS = [IM_END, END_OF_TEXT]
QWEN4_EFFORTS = ("xhigh", "high", "low", "off")
EFFORT_MAP = {"xhigh": "xhigh", "high": "high", "medium": "high", "low": "low", "off": "off", "none": "off"}


def load_tokenizer(path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def render_prompt(tokenizer, messages, *, effort: str, tools=None) -> list[int]:
    kwargs = {"reasoning_effort": effort, "preserve_thinking": True}
    if tools:
        kwargs["tools"] = tools
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **kwargs)
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)


def final_answer_text(tokenizer, output_ids: list[int]) -> str:
    """User-facing content of a Qwen4 assistant turn: text after ``</think>``, before ``<|im_end|>``."""

    ids = list(output_ids)
    for stop in STOP_TOKEN_IDS:
        if stop in ids:
            ids = ids[: ids.index(stop)]
    if THINK_CLOSE in ids:
        ids = ids[ids.index(THINK_CLOSE) + 1 :]
    return tokenizer.decode(ids).strip()


def parse_mix(spec: str) -> list[tuple[str, float]]:
    pairs = []
    for item in spec.split(","):
        name, weight = item.split(":")
        if name not in QWEN4_EFFORTS:
            raise ValueError(f"unknown Qwen4 effort {name!r}")
        pairs.append((name, float(weight)))
    total = sum(w for _, w in pairs)
    return [(name, weight / total) for name, weight in pairs]


def row_effort(row: dict, args) -> str:
    if args.effort_mix:
        draw = int.from_bytes(hashlib.blake2b(row["id"].encode(), digest_size=8).digest(), "little") / 2**64
        cumulative = 0.0
        for name, weight in args.effort_mix:
            cumulative += weight
            if draw < cumulative:
                return name
        return args.effort_mix[-1][0]
    return EFFORT_MAP.get(row.get("effort") or args.effort, "high")


def sampling_params(args, max_new_tokens: int) -> dict:
    params = {
        "max_new_tokens": max_new_tokens,
        "stop_token_ids": STOP_TOKEN_IDS,
        "no_stop_trim": True,
        "skip_special_tokens": False,
    }
    if args.temperature == 0:
        params["temperature"] = 0.0
    else:
        params.update(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k)
    return params


async def run_row(pool: Pool, tokenizer, args, row: dict, out, lock: asyncio.Lock, stats: dict):
    effort = row_effort(row, args)
    max_new = int(row.get("max_new_tokens") or args.max_new_tokens)
    if args.cap_new_tokens:
        max_new = min(max_new, args.cap_new_tokens)
    tools = row.get("tools")
    if row.get("messages"):
        conversations = [list(row["messages"])]
        turns = None
        history = []
    else:
        conversations = None
        turns = list(row["turns"])
        history = [{"role": "system", "content": row["system"]}] if row.get("system") else []
    for turn_index in range(1 if conversations else len(turns)):
        messages = conversations[0] if conversations else history + [{"role": "user", "content": turns[turn_index]}]
        prompt_ids = render_prompt(tokenizer, messages, effort=effort, tools=tools)
        if len(prompt_ids) + 16 > args.max_context or (
            args.max_prompt_tokens and len(prompt_ids) > args.max_prompt_tokens
        ):
            stats["skipped_long"] += 1
            return
        budget = min(max_new, args.max_context - len(prompt_ids))
        result = await pool.generate(prompt_ids, sampling_params(args, budget))
        output_ids = result.get("output_ids")
        if output_ids is None:
            raise RuntimeError("server did not return output_ids")
        meta = result.get("meta_info", {})
        record = {
            "id": row["id"],
            "suite": row.get("suite"),
            "category": row.get("category"),
            "source": row.get("source"),
            "mix": row.get("mix"),
            "turn": turn_index,
            "effort": effort,
            "temperature": args.temperature,
            "prompt_ids": prompt_ids,
            "output_ids": output_ids,
            "finish_reason": (meta.get("finish_reason") or {}).get("type"),
            "completion_tokens": meta.get("completion_tokens"),
            "spec_verify_ct": meta.get("spec_verify_ct"),
        }
        async with lock:
            out.write(json.dumps(record) + "\n")
            out.flush()
            stats["done"] += 1
            stats["tokens"] += len(output_ids)
            stats["verify"] += int(meta.get("spec_verify_ct") or 0)
        if conversations is None:
            history = messages + [{"role": "assistant", "content": final_answer_text(tokenizer, output_ids)}]


async def main_async(args) -> None:
    tokenizer = load_tokenizer(args.tokenizer)
    rows = [json.loads(line) for line in open(args.input, encoding="utf-8")]
    if args.shard_count > 1:
        rows = [row for index, row in enumerate(rows) if index % args.shard_count == args.shard_index]
    if args.limit:
        rows = rows[: args.limit]
    done_ids = set()
    if args.resume and os.path.exists(args.output):
        with open(args.output, encoding="utf-8") as handle:
            for line in handle:
                done_ids.add(json.loads(line)["id"])
    rows = [row for row in rows if row["id"] not in done_ids]
    pool = Pool(args.servers, args.concurrency)
    lock = asyncio.Lock()
    stats = {"done": 0, "tokens": 0, "verify": 0, "skipped_long": 0}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    start = time.time()
    with open(args.output, "a", encoding="utf-8") as out:

        async def report():
            while True:
                await asyncio.sleep(60)
                elapsed = time.time() - start
                al = stats["tokens"] / stats["verify"] if stats["verify"] else float("nan")
                print(
                    f"[{elapsed/60:.1f} min] done={stats['done']}/{len(rows)} tok={stats['tokens']} "
                    f"tok/s={stats['tokens']/elapsed:.0f} spec_AL={al:.3f} skipped_long={stats['skipped_long']}",
                    flush=True,
                )

        reporter = asyncio.create_task(report())
        queue: asyncio.Queue = asyncio.Queue()
        for row in rows:
            queue.put_nowait(row)
        failures = 0

        async def worker():
            nonlocal failures
            while True:
                try:
                    row = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    await run_row(pool, tokenizer, args, row, out, lock, stats)
                except Exception as error:  # keep long runs alive; failed rows can be resumed
                    failures += 1
                    print(f"row {row.get('id')} failed: {error!r}", flush=True)

        await asyncio.gather(*(worker() for _ in range(args.concurrency * len(args.servers))))
        reporter.cancel()
    elapsed = time.time() - start
    al = stats["tokens"] / stats["verify"] if stats["verify"] else float("nan")
    print(
        f"finished rows={len(rows)} records={stats['done']} failures={failures} tokens={stats['tokens']} "
        f"elapsed={elapsed:.0f}s spec_AL={al:.3f} skipped_long={stats['skipped_long']}",
        flush=True,
    )


def parse_args(argv: Optional[list[str]] = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--servers", nargs="+", default=["http://127.0.0.1:30000"])
    parser.add_argument("--concurrency", type=int, default=64, help="in-flight requests per server")
    parser.add_argument("--tokenizer", default="/data/models/Qwen4-35B-A3B")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--effort-mix", type=parse_mix, default=None, help="e.g. xhigh:0.3,high:0.4,low:0.2,off:0.1")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--cap-new-tokens", type=int, default=0, help="upper bound on per-row max_new_tokens")
    parser.add_argument("--max-context", type=int, default=131072)
    parser.add_argument("--max-prompt-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
