"""End-to-end decode throughput judge for Qwen4-35B-A3B (PyTorch harness, one GPU).

Replays the exact per-turn requests SGLang served (``prompt_ids`` of an eval rollout file) with each method and
reports decode throughput (tokens / decode second), acceptance length and per-request rows, suite by suite.

  python -m qwen4.eval.bench_e2e --method dflash2:8 --temperature 1.0 --concurrency 1 --out reports/e2e/dflash2_t1_c1

Methods: ``ar``; ``dflash2:<block>`` (official drafter, default block 8);
``ubtree:<ckpt>[:<budget>:<width>[:<tail temperature>[:<block>]]]`` or ``ubtree:<ckpt>:<profile>``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import torch

from muse.eval.bench_e2e import BUDGETS, DEFAULT_BUDGET, load_requests, warmup
from muse.harness.decoder import Decoder, MethodSpec
from muse.harness.draft_engine import DraftEngine
from muse.harness.speculative import SamplingParams
from qwen4.data.rollouts import STOP_TOKEN_IDS
from qwen4.eval.replay_eval import load_draft
from qwen4.harness.target_engine import Qwen4TargetEngine
from qwen4.target import CAPTURE_LAYER_OUTPUT, DEFAULT_DRAFT_PATH, load_qwen4_text_target

DEFAULT_ROLLOUTS = os.environ.get("QWEN4_EVAL_ROLLOUTS", "/home/tlwu/ubtree_qwen4/eval/rollouts_t1.jsonl")
DEFAULT_TAPS = [19, 23, 27, 31, 35]

__all__ = ["BUDGETS", "DEFAULT_BUDGET", "Qwen4Decoder", "build", "parse_method"]


class Qwen4Decoder(Decoder):
    stop_tokens = tuple(STOP_TOKEN_IDS)


def parse_method(spec: str, device):
    """Returns (MethodSpec, draft model or None, block)."""

    parts = spec.split(":")
    if parts[0] == "ar":
        return MethodSpec("ar"), None, 1
    if parts[0] == "dflash2":
        block = int(parts[1]) if len(parts) > 1 else 8
        path = parts[2] if len(parts) > 2 else DEFAULT_DRAFT_PATH
        return MethodSpec("dflash2"), load_draft(path, device), block
    if parts[0] == "ubtree":
        path = parts[1]
        config = json.load(open(os.path.join(path, "config.json")))
        meta = config.get("dflash_config", {}).get("bigram_selector", {})
        profiles = meta.get("inference_profiles", {})
        if len(parts) == 3 and parts[2] in profiles:
            meta = {**meta, **profiles[parts[2]]}
            parts = parts[:2]
        budget = int(parts[2]) if len(parts) > 2 else int(meta.get("tree_budget", 15))
        width = int(parts[3]) if len(parts) > 3 else int(meta.get("tree_supertree_width", 12))
        tail_temperature = float(parts[4]) if len(parts) > 4 else float(meta.get("tail_temperature", 1.0))
        block = int(parts[5]) if len(parts) > 5 else int(config.get("block_size", 16))
        candidate_k = int(parts[6]) if len(parts) > 6 else int(meta.get("candidate_k", 64))
        draft = load_draft(path, device)
        spec = MethodSpec("ubtree", budget=budget, width=width, candidate_k=candidate_k, tail_temperature=tail_temperature)
        return spec, draft, block
    raise ValueError(f"unknown method {spec}")


def build(target, method, draft, block, sampling, *, max_batch: int, max_len: int, seed: int = 0, moe_backend="grouped"):
    nodes = method.budget + 1 if method.name == "ubtree" else block
    layer_ids = list(draft.target_layer_ids) if draft is not None else DEFAULT_TAPS
    taps = target.capture_layers(layer_ids, CAPTURE_LAYER_OUTPUT)
    engine = Qwen4TargetEngine(
        target,
        max_batch=max_batch,
        max_len=max_len,
        capture_layers=taps,
        max_nodes=max(nodes, 16),
        max_depth=max(15, block - 1),
        moe_backend=moe_backend,
    )
    draft_engine = None
    if draft is not None:
        draft_engine = DraftEngine(draft, target, max_batch=max_batch, max_len=max_len, block=block, block_causal=True)
    decoder = Qwen4Decoder(engine, method, sampling, draft_engine=draft_engine, seed=seed)
    return engine, draft_engine, decoder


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
    parser.add_argument("--moe", default="grouped", choices=["grouped", "fused"])
    parser.add_argument("--out", required=True, help="output prefix (.jsonl rows, .json summary)")
    args = parser.parse_args()

    device = torch.device("cuda")
    target = load_qwen4_text_target(device=device)
    method, draft, block = parse_method(args.method, device)
    sampling = SamplingParams(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
    grouped = load_requests(args.rollouts, set(args.suites) if args.suites else None, args.per_suite)
    nodes = method.budget + 1 if method.name == "ubtree" else block
    max_len = max(len(r.prompt_ids) + r.max_new_tokens for rs in grouped.values() for r in rs) + nodes + 128
    engine, _, decoder = build(
        target, method, draft, block, sampling, max_batch=args.concurrency, max_len=max_len, seed=args.seed,
        moe_backend=args.moe,
    )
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
