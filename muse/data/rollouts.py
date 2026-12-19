"""Token-exact rollout generation against SGLang ``/generate`` servers.

Prompts are rendered with Muse's chat template on the client, so the saved ``prompt_ids`` and
``output_ids`` are exactly the token stream the target processed and sampled. Multi-turn prompts are
generated turn by turn; earlier turns enter the history as their final user-facing answer (Muse's
template then omits earlier reasoning, matching normal chat usage).

Input JSONL rows: ``{"id", "turns" | "messages", "system"?, "tools"?, "effort"?, ...}``.
``messages`` (a full conversation ending in a user/tool turn) takes precedence over ``turns``.
Output JSONL rows add ``turn``, ``prompt_ids``, ``output_ids``, ``finish_reason`` and spec stats.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import random
import time
from typing import Optional

import httpx

EOT = 200008
EOS = 200001
EOM = 200007
STOP_TOKEN_IDS = [EOT, EOS]


def render_prompt(tokenizer, messages, *, effort: str, tools=None) -> list[int]:
    kwargs = {"reasoning_effort": effort}
    if tools:
        kwargs["tools"] = tools
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, **kwargs
    )
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)


def final_answer_text(tokenizer, output_ids: list[int]) -> str:
    """Text of the last ``to=user`` message in a Muse assistant turn (empty if none)."""

    text = tokenizer.decode(output_ids, skip_special_tokens=False)
    marker = "to=user<|message|>"
    if marker not in text:
        return ""
    answer = text.rsplit(marker, 1)[1]
    for end in ("<|eot|>", "<|eom|>", "<|end_of_text|>"):
        answer = answer.split(end, 1)[0]
    return answer


class Pool:
    def __init__(self, urls: list[str], per_server: int) -> None:
        self.urls = urls
        self.cycle = itertools.cycle(urls)
        self.semaphore = asyncio.Semaphore(per_server * len(urls))
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(7200.0, connect=30.0),
            limits=httpx.Limits(
                max_connections=per_server * len(urls) + 16,
                max_keepalive_connections=per_server * len(urls) + 16,
            ),
        )

    async def generate(self, input_ids: list[int], sampling: dict) -> dict:
        payload = {"input_ids": input_ids, "sampling_params": sampling, "stream": False}
        async with self.semaphore:
            for attempt in range(8):
                url = next(self.cycle)
                try:
                    response = await self.client.post(f"{url}/generate", json=payload)
                    response.raise_for_status()
                    return response.json()
                except (httpx.HTTPError, json.JSONDecodeError) as error:
                    if attempt == 7:
                        raise
                    await asyncio.sleep(2.0 * (attempt + 1) + random.random())
                    last_error = error
            raise RuntimeError(f"generation failed: {last_error}")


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
    effort = row.get("effort") or args.effort
    max_new = int(row.get("max_new_tokens") or args.max_new_tokens)
    tools = row.get("tools")
    if row.get("messages"):
        conversations = [list(row["messages"])]
        turns = None
    else:
        base = [{"role": "system", "content": row["system"]}] if row.get("system") else []
        conversations = None
        turns = list(row["turns"])
    history = [] if conversations else list(base)
    for turn_index in range(1 if conversations else len(turns)):
        messages = conversations[0] if conversations else history + [
            {"role": "user", "content": turns[turn_index]}
        ]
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
            raise RuntimeError("server did not return output_ids; upgrade SGLang")
        meta = result.get("meta_info", {})
        record = {
            "id": row["id"],
            "suite": row.get("suite"),
            "category": row.get("category"),
            "source": row.get("source"),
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
            history = messages + [
                {"role": "assistant", "content": final_answer_text(tokenizer, output_ids)}
            ]


async def main_async(args) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    rows = [json.loads(line) for line in open(args.input, encoding="utf-8")]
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
                    f"[{elapsed/60:.1f} min] done={stats['done']} tok={stats['tokens']} "
                    f"tok/s={stats['tokens']/elapsed:.0f} spec_AL={al:.3f} "
                    f"skipped_long={stats['skipped_long']}",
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
        f"finished rows={len(rows)} records={stats['done']} failures={failures} "
        f"tokens={stats['tokens']} elapsed={elapsed:.0f}s spec_AL={al:.3f} "
        f"skipped_long={stats['skipped_long']}",
        flush=True,
    )


def parse_args(argv: Optional[list[str]] = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--servers", nargs="+", default=["http://127.0.0.1:30000"])
    parser.add_argument("--concurrency", type=int, default=64, help="in-flight requests per server")
    parser.add_argument("--tokenizer", default="/data/models/Muse-Glimmer-1.5-30B")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--max-context", type=int, default=131072)
    parser.add_argument("--max-prompt-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
