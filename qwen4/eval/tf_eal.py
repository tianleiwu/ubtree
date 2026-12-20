"""Teacher-forced expected acceptance length (TF-EAL) for Qwen4 drafters (see ``muse.eval.tf_eal``).

Every ``--stride`` tokens of a fixed rollout the drafter proposes, the target verifies the whole tree (tree-exact
Qwen4 verify) and the walk's expected accepted length is computed in closed form; the reported AL is the
harmonic mean of per-position expected step lengths (paired, low-variance model selection).

  python -m qwen4.eval.tf_eal --method ubtree:CKPT:15:12:0.5 --per-suite 12 --out reports/tf/name
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch

from muse.eval.tf_eal import _estimates, make_expectation_post
from muse.harness.speculative import SamplingParams, chain_structure, make_draft_post
from qwen4.eval.bench_e2e import DEFAULT_ROLLOUTS, build, parse_method
from qwen4.target import load_qwen4_text_target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, help="dflash2:<block> or ubtree:<ckpt>[:budget:width[:tau]]")
    parser.add_argument("--rollouts", default=DEFAULT_ROLLOUTS)
    parser.add_argument("--suites", nargs="*", default=None)
    parser.add_argument("--per-suite", type=int, default=12)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--max-new", type=int, default=4096, help="positions evaluated per rollout")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    target = load_qwen4_text_target(device=device)
    method, draft, block = parse_method(args.method, device)
    if draft is None:
        raise ValueError("TF-EAL needs a drafter")
    sampling = SamplingParams(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
    grouped: dict = defaultdict(list)
    for line in open(args.rollouts, encoding="utf-8"):
        row = json.loads(line)
        if (args.suites and row["suite"] not in args.suites) or len(grouped[row["suite"]]) >= args.per_suite:
            continue
        if len(row["output_ids"]) > args.stride:
            grouped[row["suite"]].append(row)
    max_len = max(len(r["prompt_ids"]) + min(len(r["output_ids"]), args.max_new) for rs in grouped.values() for r in rs)
    max_len += 256
    engine, draft_engine, _ = build(target, method, draft, block, sampling, max_batch=1, max_len=max_len)
    draft_engine.post = make_draft_post(method, draft, target, sampling, compile=True)
    engine.post = make_expectation_post(target, sampling, max_depth=block - 1)
    chain = chain_structure(1, block - 1, device) if method.name == "dflash2" else None

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    summary = {"method": args.method, "sampling": vars(sampling), "stride": args.stride, "suites": {}}
    per_point: dict = {}
    depth_points: dict = {}
    start_time = time.time()
    for suite, rows in grouped.items():
        values, capped, row_ids = [], [], []
        for index, row in enumerate(rows):
            out = row["output_ids"][: args.max_new]
            engine.reset(0)
            draft_engine.reset(0)
            _, aux = engine.prefill(0, torch.tensor(row["prompt_ids"], device=device))
            draft_engine.extend_context(0, aux)
            for t in range(0, len(out) - 1, args.stride):
                anchors = torch.tensor([out[t]], device=device)
                outputs = draft_engine.propose([0], anchors)
                if chain is not None:
                    depths, parents, ancestors = chain
                    tokens, layout = outputs[1], outputs[2:]
                    valid = torch.ones_like(tokens, dtype=torch.bool)
                else:
                    tokens, depths, parents, ancestors, valid = outputs[1:6]
                    layout = outputs[6:]
                post_inputs = (tokens, parents, valid) if sampling.greedy else (tokens, parents, valid, *layout)
                verify = engine.verify([0], tokens, depths, ancestors, post_inputs)
                values.append(float(verify.extra[0][0]))
                capped.append(float(verify.extra[1][0]))
                row_ids.append(index)
                chunk = torch.tensor(out[t : t + args.stride], device=device)
                _, aux = engine.prefill(0, chunk)
                draft_engine.extend_context(0, aux)
        per_point[suite] = lengths = 1.0 + np.asarray(values)
        depth_points[f"{suite}__full"] = np.asarray(capped)
        depth_points[f"{suite}__row"] = np.asarray(row_ids)
        stats = {"points": int(lengths.size), **_estimates(lengths), "p_full_depth": float(np.mean(capped))}
        summary["suites"][suite] = stats
        print(f"{suite:24s} points {stats['points']:6d} AL {stats['al']:.3f} +- {stats['al_stderr']:.3f}"
              f" (arithmetic {stats['eal_mean']:.3f}, P(full depth) {stats['p_full_depth']:.3f})"
              f" ({time.time() - start_time:.0f}s)", flush=True)
    every = np.concatenate(list(per_point.values()))
    summary["overall"] = {"points": int(every.size), **_estimates(every)}
    json.dump(summary, open(args.out + ".json", "w"), indent=1)
    np.savez(args.out + ".npz", **per_point)
    np.savez(args.out + ".depth.npz", **depth_points)
    print("overall", json.dumps(summary["overall"]))


if __name__ == "__main__":
    main()
