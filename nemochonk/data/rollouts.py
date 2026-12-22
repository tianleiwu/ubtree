"""Token-exact NemoChonk rollouts with the Mistral vLLM fork (one engine per GPU, continuous batching).

Each worker renders prompts with ``nemochonk.data.chat`` (the ONNX package template), keeps ``--max-running``
requests in flight through ``LLMEngine.add_request/step`` and appends finished turns to its own JSONL. Multi-turn
rows are generated turn by turn (the next turn's history holds the previous final answer). Reruns resume: finished
(id, turn) pairs are skipped.

Sampling per row (``--sampling``): ``mix`` = 25% greedy / 75% the model card's T=1, top-p 1, min-p 0.005 (the card
warns that top-p 0.95 makes endless generations more likely); ``greedy``; ``t1`` = T=1, top-k 20, top-p 0.95 (the
benchmark protocol, used for eval rollouts).

  CUDA_VISIBLE_DEVICES=3 python -m nemochonk.data.rollouts --prompts train.jsonl --out rollouts/train_w3.jsonl \
      --worker 3 --num-workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from nemochonk.data.chat import EOS, assign_effort, final_answer, load_tokenizer, render, unit_hash

MODEL = "/data/models/NemoChonk-Nano-95B-A7B-Preview"


def sampling_for(row_id: str, mode: str, max_tokens: int):
    from vllm import SamplingParams

    seed = int(unit_hash("seed/" + row_id) * (1 << 31))
    if mode == "mix":
        mode = "greedy" if unit_hash("sampling/" + row_id) < 0.25 else "minp"
    common = dict(max_tokens=max_tokens, detokenize=False, stop_token_ids=[EOS])
    if mode == "greedy":
        return "greedy", SamplingParams(temperature=0.0, **common)
    if mode == "minp":
        return "minp", SamplingParams(temperature=1.0, top_p=1.0, min_p=0.005, seed=seed, **common)
    if mode == "t1":
        return "t1", SamplingParams(temperature=1.0, top_k=20, top_p=0.95, seed=seed, **common)
    raise ValueError(mode)


def load_rows(path: str, worker: int, num_workers: int, limit: int):
    rows = []
    with open(path) as f:
        for index, line in enumerate(f):
            if index % num_workers != worker:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="rows per worker (0 = all)")
    parser.add_argument("--sampling", choices=["mix", "greedy", "minp", "t1"], default="mix")
    parser.add_argument("--effort", default="", help="force one reasoning effort (default: per-row 25/50/25 max/high/low)")
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    parser.add_argument("--max-prompt", type=int, default=24576)
    parser.add_argument("--max-model-len", type=int, default=49152)
    parser.add_argument("--max-running", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--spec-tokens", type=int, default=3, help="MTP draft tokens (0 = no speculative decoding)")
    parser.add_argument("--max-batched-tokens", type=int, default=16384)
    parser.add_argument("--token-budget", type=int, default=0, help="stop after this many generated tokens")
    args = parser.parse_args()

    from vllm import EngineArgs, LLMEngine

    tok = load_tokenizer()
    rows = load_rows(args.prompts, args.worker, args.num_workers, args.limit)
    done = set()
    generated = 0
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done.add((r["id"], r["turn"]))
                generated += len(r["output_ids"])
    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=MODEL,
            tokenizer_mode="mistral",
            config_format="mistral",
            load_format="mistral",
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_running,
            max_num_batched_tokens=args.max_batched_tokens,
            speculative_config=(
                {"method": "mtp", "num_speculative_tokens": args.spec_tokens} if args.spec_tokens > 0 else None
            ),
        )
    )
    out = open(args.out, "a")
    pending = iter(rows)
    state = {}  # request id -> (row, turn, history, effort, sampling name)
    stats = {"tokens": generated, "rows": 0, "skipped_long": 0, "t0": time.time(), "start": generated}

    def start_turn(row, turn: int, history: list) -> bool:
        effort = args.effort or row.get("nemochonk_effort") or assign_effort(row["id"])
        if "messages" in row:
            messages = row["messages"]
        else:
            messages = ([{"role": "system", "content": row["system"]}] if row.get("system") else []) + history + [
                {"role": "user", "content": row["turns"][turn]}
            ]
        try:
            prompt = render(tok, messages, effort=effort, tools=row.get("tools"))
        except Exception as exc:  # malformed conversation
            print(f"skip {row['id']}: {exc}", file=sys.stderr)
            return False
        if len(prompt) > args.max_prompt:
            stats["skipped_long"] += 1
            return False
        budget = min(int(row.get("max_new_tokens") or args.max_new_tokens), args.max_new_tokens,
                     args.max_model_len - len(prompt))
        name, params = sampling_for(f"{row['id']}/{turn}", args.sampling, budget)
        rid = f"{row['id']}#{turn}"
        state[rid] = (row, turn, messages, effort, name, prompt)
        engine.add_request(rid, {"prompt_token_ids": prompt}, params)
        return True

    def refill():
        while len(state) < args.max_running:
            if args.token_budget and stats["tokens"] >= args.token_budget:
                return
            row = next(pending, None)
            if row is None:
                return
            turns = 1 if "messages" in row else len(row["turns"])
            if all((row["id"], t) in done for t in range(turns)):
                continue
            if (row["id"], 0) in done:
                continue  # partially finished multi-turn rows are not resumed
            start_turn(row, 0, [])

    refill()
    last = time.time()
    while state:
        for output in engine.step():
            if not output.finished:
                continue
            row, turn, messages, effort, name, prompt = state.pop(output.request_id)
            ids = list(output.outputs[0].token_ids)
            record = {
                "id": row["id"], "turn": turn, "mix": row.get("mix") or row.get("source") or row.get("suite"),
                "category": row.get("category"), "suite": row.get("suite"), "effort": effort, "sampling": name,
                "prompt_ids": prompt, "output_ids": ids, "finish_reason": output.outputs[0].finish_reason,
            }
            out.write(json.dumps(record) + "\n")
            stats["tokens"] += len(ids)
            stats["rows"] += 1
            if "turns" in row and "messages" not in row and turn + 1 < len(row["turns"]):
                history = [m for m in messages if m["role"] != "system"] + [
                    {"role": "assistant", "content": final_answer(tok, ids) or "(no answer)"}
                ]
                start_turn(row, turn + 1, history)
        refill()
        if time.time() - last > 60:
            out.flush()
            rate = (stats["tokens"] - stats["start"]) / (time.time() - stats["t0"])
            print(f"[w{args.worker}] turns {stats['rows']} tokens {stats['tokens'] / 1e6:.2f}M ({rate:.0f} tok/s) "
                  f"running {len(state)} skipped_long {stats['skipped_long']}", file=sys.stderr, flush=True)
            last = time.time()
    out.close()
    print(f"[w{args.worker}] done: turns {stats['rows']} tokens {stats['tokens']}", file=sys.stderr)


if __name__ == "__main__":
    main()
