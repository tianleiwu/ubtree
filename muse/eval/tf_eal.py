"""Teacher-forced expected acceptance length (TF-EAL): a low-variance T>0 model-selection metric.

Free-running T=1 benchmarks diverge into different texts per run, so comparing drafters or tree settings
on a few hundred requests is noisy. Here every method sees the same text: the harness is teacher-forced
along fixed rollouts (``prompt_ids`` + ``output_ids``). Every ``--stride`` tokens the drafter proposes from
the current position (fresh proposal sampling), the target verifies the whole tree (tree attention, so
``p`` is known at every node), and the walk's expected accepted length is computed in closed form
(:func:`muse.harness.speculative.expected_accept`); greedy uses the deterministic matching length. The
context then advances by prefilling the next ``stride`` rollout tokens. The reported AL is the harmonic
mean of the per-position expected step lengths, which is what a free-running decoder achieves.

  python -m muse.eval.tf_eal --method ubtree:CKPT:63:16:0.5 --per-suite 12 --out reports/tf/name
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch

from muse.attention import register_muse_fa3
from muse.eval.bench_e2e import DEFAULT_ROLLOUTS, parse_method
from muse.harness.draft_engine import DraftEngine
from muse.harness.speculative import (
    SamplingParams,
    chain_structure,
    expected_accept,
    greedy_walk,
    make_draft_post,
    sparse_probs,
)
from muse.harness.target_engine import TargetEngine
from muse.target import load_muse_text_target


def _estimates(lengths: np.ndarray) -> dict:
    """Free-running AL (tokens per step) from per-position expected step lengths ``E[L(x)]`` at uniformly
    spaced positions: steps start at rate ``1 / E[L(x)]`` per token, so the long-run AL is their harmonic
    mean (the arithmetic mean over-weights easy regions). Delta-method standard error."""

    inverse = 1.0 / lengths
    mean_inverse = inverse.mean()
    stderr = inverse.std(ddof=1) / np.sqrt(max(1, inverse.size - 1)) / mean_inverse**2
    return {"al": float(1.0 / mean_inverse), "al_stderr": float(stderr), "eal_mean": float(lengths.mean())}


def _node_depths(parents, valid, iterations):
    child = valid & (parents >= 0)
    par = parents.clamp(min=0)
    depth = torch.zeros_like(parents)
    for _ in range(iterations):
        depth = torch.where(child, depth.gather(1, par) + 1, depth)
    return depth


def make_expectation_post(target, sampling: SamplingParams, max_depth: int = 15):
    """Verification post returning E[accepted draft tokens] [B] instead of walking, and the probability that the
    accepted path reaches depth ``max_depth`` (the block's last draft position: the headroom a larger block
    would use)."""

    if sampling.greedy:

        def post(final, aux, slots, starts, tokens, parents, valid):
            iterations = min(tokens.shape[1] - 1, max_depth)
            argmax = target.true_logits(final).argmax(-1)
            on_path, _ = greedy_walk(tokens, parents, valid, argmax, depth_limit=iterations)
            capped = (on_path & (_node_depths(parents, valid, iterations) == max_depth)).any(1)
            return (on_path.sum(1) - 1).float(), capped.float()

        return post

    def post(final, aux, slots, starts, tokens, parents, valid, sampled, q_sampled, tail_ids, tail_q):
        p_ids, p_probs = sparse_probs(target.true_logits(final), sampling)
        iterations = min(tokens.shape[1] - 1, max_depth)
        expected, reach = expected_accept(
            p_ids, p_probs, tokens, parents, valid, sampled, q_sampled, iterations, return_reach=True
        )
        capped = (reach * (_node_depths(parents, valid, iterations) == max_depth)).sum(1)
        return expected, capped

    return post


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
    target = load_muse_text_target(device=device, attn_implementation=register_muse_fa3())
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
    max_len += 128
    engine = TargetEngine(
        target, max_batch=1, max_len=max_len, capture_layers=list(draft.target_layer_ids), max_depth=max(15, block - 1)
    )
    draft_engine = DraftEngine(draft, target, max_batch=1, max_len=max_len, block=block)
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
    # Per-point P(full depth) and rollout index, for muse.eval.block_headroom.
    np.savez(args.out + ".depth.npz", **depth_points)
    print("overall", json.dumps(summary["overall"]))


if __name__ == "__main__":
    main()
