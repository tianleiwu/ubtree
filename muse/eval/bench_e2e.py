"""End-to-end decode throughput judge (PyTorch harness, one GPU).

Replays the exact per-turn requests SGLang served (``prompt_ids`` of an eval rollout file) with each
method and reports system decode throughput (tokens / decode second, from the step log), acceptance
length and per-request rows. Each suite runs separately so batches never mix suites.

  python -m muse.eval.bench_e2e --method dflash2:8 --temperature 1.0 --concurrency 1 \
      --out /home/tlwu/ubtree_muse/reports/e2e/dflash2_b8_t1_c1

Methods: ``ar``, ``dflash2:<block>`` (official DFlash-2 drafter),
``ubtree:<ckpt>[:<budget>:<width>[:<tail temperature>[:<block>]]]`` or ``ubtree:<ckpt>:<profile>`` (block 16 unless
overridden, e.g. 32 to draft 31 positions with a block-16-trained drafter; defaults
and named ``inference_profiles`` such as ``bs1``/``bs4`` come from the checkpoint's ``bigram_selector`` config).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import torch

from muse.attention import register_muse_fa3
from muse.eval.replay_eval import load_draft
from muse.harness.decoder import Decoder, MethodSpec, Request
from muse.harness.draft_engine import DraftEngine
from muse.harness.speculative import SamplingParams
from muse.harness.target_engine import TargetEngine
from muse.target import DEFAULT_DRAFT_PATH, load_muse_text_target

DEFAULT_ROLLOUTS = os.environ.get("MUSE_EVAL_ROLLOUTS", "/home/tlwu/ubtree_muse/eval/rollouts_t1.jsonl")
BUDGETS = {"lcb_v6": 8192}
DEFAULT_BUDGET = 2048


def parse_method(spec: str, device):
    """Returns (MethodSpec, draft model or None, block)."""

    parts = spec.split(":")
    if parts[0] == "ar":
        return MethodSpec("ar"), None, 1
    if parts[0] == "dflash2":
        block = int(parts[1]) if len(parts) > 1 else 8
        return MethodSpec("dflash2"), load_draft(DEFAULT_DRAFT_PATH, device), block
    if parts[0] == "ubtree":
        path = parts[1]
        config = json.load(open(os.path.join(path, "config.json")))
        meta = config.get("dflash_config", {}).get("bigram_selector", {})
        profiles = meta.get("inference_profiles", {})
        if len(parts) == 3 and parts[2] in profiles:  # ubtree:<ckpt>:<profile name>
            meta = {**meta, **profiles[parts[2]]}
            parts = parts[:2]
        budget = int(parts[2]) if len(parts) > 2 else int(meta.get("tree_budget", 31))
        width = int(parts[3]) if len(parts) > 3 else int(meta.get("tree_supertree_width", 12))
        tail_temperature = float(parts[4]) if len(parts) > 4 else float(meta.get("tail_temperature", 1.0))
        block = int(parts[5]) if len(parts) > 5 else int(config.get("block_size", 16))
        candidate_k = int(meta.get("candidate_k", 64))
        draft = load_draft(path, device)
        spec = MethodSpec("ubtree", budget=budget, width=width, candidate_k=candidate_k, tail_temperature=tail_temperature)
        return spec, draft, block
    raise ValueError(f"unknown method {spec}")


def load_requests(path: str, suites, per_suite: int) -> dict:
    grouped: dict = defaultdict(list)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            suite = row["suite"]
            if suites and suite not in suites:
                continue
            if per_suite and len(grouped[suite]) >= per_suite:
                continue
            grouped[suite].append(
                Request(
                    f"{row['id']}#{row.get('turn', 0)}",
                    row["prompt_ids"],
                    BUDGETS.get(suite, DEFAULT_BUDGET),
                    suite,
                    row.get("category", ""),
                )
            )
    return grouped


def warmup(decoder: Decoder, concurrency: int, steps: int = 3) -> None:
    """Capture the draft/verify graphs for every batch size before timing."""

    prompt = list(range(1000, 1064))
    for batch in range(1, concurrency + 1):
        active = {slot: decoder._admit(slot, Request(f"warm{slot}", prompt, 1 << 30)) for slot in range(batch)}
        for state in active.values():
            state.finish = None
        for _ in range(steps):
            decoder.step(active)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True)
    parser.add_argument("--rollouts", default=DEFAULT_ROLLOUTS)
    parser.add_argument("--suites", nargs="*", default=None)
    parser.add_argument("--per-suite", type=int, default=0, help="first N requests per suite (0 = all)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="output prefix (.jsonl rows, .json summary)")
    args = parser.parse_args()

    device = torch.device("cuda")
    target = load_muse_text_target(device=device, attn_implementation=register_muse_fa3())
    method, draft, block = parse_method(args.method, device)
    sampling = SamplingParams(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
    grouped = load_requests(args.rollouts, set(args.suites) if args.suites else None, args.per_suite)
    # Slack covers the largest verified tree written past the committed length near a request's end.
    nodes = method.budget + 1 if method.name == "ubtree" else block
    max_len = max(len(r.prompt_ids) + r.max_new_tokens for rs in grouped.values() for r in rs) + nodes + 64
    layer_ids = list(draft.target_layer_ids) if draft is not None else [1, 13, 25, 37, 49]
    engine = TargetEngine(
        target, max_batch=args.concurrency, max_len=max_len, capture_layers=layer_ids, max_depth=max(15, block - 1)
    )
    draft_engine = None
    if draft is not None:
        draft_engine = DraftEngine(draft, target, max_batch=args.concurrency, max_len=max_len, block=block)
    decoder = Decoder(engine, method, sampling, draft_engine=draft_engine, seed=args.seed)
    warmup(decoder, args.concurrency)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    summary = {"method": args.method, "block": block, "sampling": vars(sampling), "concurrency": args.concurrency,
               "method_spec": vars(method), "suites": {}}
    totals = defaultdict(float)
    with open(args.out + ".jsonl", "w", encoding="utf-8") as handle:
        for suite, requests in grouped.items():
            start = time.perf_counter()
            results, stats = decoder.run(requests, args.concurrency)
            for r in results:
                row = {
                    "id": r.id, "suite": r.suite, "category": r.category, "prompt_tokens": r.prompt_tokens,
                    "output_tokens": len(r.output_ids), "rounds": r.rounds, "decode_seconds": r.decode_seconds,
                    "prefill_seconds": r.prefill_seconds, "finish": r.finish, "output_ids": r.output_ids,
                }
                handle.write(json.dumps(row) + "\n")
            summary["suites"][suite] = {k: round(v, 4) for k, v in stats.items()}
            for key in ("decode_seconds", "decode_tokens", "rounds", "wall_seconds", "prefill_seconds"):
                totals[key] += stats[key]
            print(f"{suite:24s} n={len(results):3d} AL {stats['al']:.3f} decode {stats['decode_tps']:.1f} tok/s "
                  f"step {stats['mean_step_ms']:.2f} ms ({time.perf_counter() - start:.0f}s)", flush=True)
    summary["overall"] = {
        "decode_tokens": totals["decode_tokens"],
        "rounds": totals["rounds"],
        "al": totals["decode_tokens"] / max(1, totals["rounds"]),
        "decode_tps": totals["decode_tokens"] / max(1e-9, totals["decode_seconds"]),
        "decode_seconds": totals["decode_seconds"],
        "wall_seconds": totals["wall_seconds"],
    }
    json.dump(summary, open(args.out + ".json", "w"), indent=1)
    print("overall", json.dumps({k: round(v, 3) for k, v in summary["overall"].items()}))


if __name__ == "__main__":
    main()
