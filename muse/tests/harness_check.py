"""GPU consistency and speed checks for the harness (run directly; needs one H200).

  CUDA_VISIBLE_DEVICES=1 python -m muse.tests.harness_check [--ubtree CKPT]
"""

from __future__ import annotations

import argparse
import json

import torch

from muse.attention import register_muse_fa3
from muse.eval.replay_eval import load_draft
from muse.harness.decoder import Decoder, MethodSpec, Request
from muse.harness.draft_engine import DraftEngine
from muse.harness.speculative import SamplingParams, chain_structure
from muse.harness.target_engine import TargetEngine
from muse.target import CAPTURE_LAYER_OUTPUT, DEFAULT_DRAFT_PATH, load_muse_text_target


def first_divergence(a, b) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def run(target, draft, method, sampling, request, layer_ids, block, max_len):
    engine = TargetEngine(target, max_batch=1, max_len=max_len, capture_layers=layer_ids)
    draft_engine = None
    if draft is not None:
        draft_engine = DraftEngine(draft, target, max_batch=1, max_len=max_len, block=block)
    results, stats = Decoder(engine, method, sampling, draft_engine=draft_engine).run([request], 1)
    return results[0].output_ids, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ubtree", default="/home/tlwu/ubtree_muse/ckpt/init_k64_w1024")
    parser.add_argument("--tokens", type=int, default=384)
    args = parser.parse_args()
    device = torch.device("cuda")
    target = load_muse_text_target(device=device, attn_implementation=register_muse_fa3())
    dflash2 = load_draft(DEFAULT_DRAFT_PATH, device)
    ubtree = load_draft(args.ubtree, device)
    rows = [json.loads(line) for line in open("/home/tlwu/ubtree_muse/eval/gate/rollouts_greedy.jsonl")]
    row = next(r for r in rows if r["suite"] == "speed_qualitative" and len(r["output_ids"]) > 1000)
    prompt = row["prompt_ids"]
    layer_ids = list(dflash2.target_layer_ids)
    max_len = len(prompt) + args.tokens + 128

    # 1) Graph verify (16-node chain) vs HF reference forward.
    engine = TargetEngine(target, max_batch=1, max_len=max_len, capture_layers=layer_ids)
    engine.post = lambda final, *_: (target.true_logits(final),)
    seq = torch.tensor(prompt + row["output_ids"][:40], device=device)
    ref_final, _, _ = target.forward_features(seq[None], layer_ids, CAPTURE_LAYER_OUTPUT)
    engine.prefill(0, seq[: len(prompt)])
    depths, _, ancestors = chain_structure(1, 15, device)
    out = engine.verify([0], seq[None, len(prompt) : len(prompt) + 16], depths, ancestors)
    ref_logits = target.true_logits(ref_final[0, len(prompt) : len(prompt) + 16])
    got = out.extra[0][0]
    print("verify logits max|diff|", round((got - ref_logits).abs().max().item(), 4),
          "argmax agree", (got.argmax(-1) == ref_logits.argmax(-1)).float().mean().item())
    del engine

    request = Request(row["id"], prompt, max_new_tokens=args.tokens)
    greedy = SamplingParams(temperature=0)
    ar, ar_stats = run(target, None, MethodSpec("ar"), greedy, request, layer_ids, 1, max_len)
    print("AR greedy", {k: round(v, 3) for k, v in ar_stats.items()})
    print("  vs SGLang greedy rollout: first divergence", first_divergence(ar, row["output_ids"]), "of", len(ar))
    configs = [
        ("dflash2-b8", dflash2, MethodSpec("dflash2"), 8),
        ("dflash2-b16", dflash2, MethodSpec("dflash2"), 16),
        ("ubtree-init-b16-n32", ubtree, MethodSpec("ubtree", budget=31, width=12), 16),
    ]
    for name, draft, method, block in configs:
        out_ids, stats = run(target, draft, method, greedy, request, layer_ids, block, max_len)
        print(name, "greedy", {k: round(v, 3) for k, v in stats.items()})
        print("  vs AR: first divergence", first_divergence(ar, out_ids), "of", len(ar))
    sampled = SamplingParams(temperature=1.0, top_k=20, top_p=0.95)
    for name, draft, method, block in [("ar", None, MethodSpec("ar"), 1)] + configs:
        _, stats = run(target, draft, method, sampled, request, layer_ids, block, max_len)
        print(name, "T=1", {k: round(v, 3) for k, v in stats.items() if k in ("al", "decode_tps", "mean_step_ms", "decode_tokens")})


if __name__ == "__main__":
    main()
