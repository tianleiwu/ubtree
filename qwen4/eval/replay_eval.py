"""Sequential-replay acceptance-length evaluation of DFlash-family drafters on Qwen4 rollouts.

Gate 0 (official DFlash-2 B8 vs SGLang, both capture conventions):
  python -m qwen4.eval.replay_eval --rollouts gate/gate_greedy.jsonl --methods gate \
      --conventions layer_input layer_output --output reports/gate0_greedy.json
Training-free tree headroom of the DFlash-2 lattice:
  python -m qwen4.eval.replay_eval --rollouts eval/rollouts_greedy.jsonl --methods headroom --output ...
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import time

import torch

from muse.replay import (
    DraftRunner,
    ReplayMethod,
    SamplingSpec,
    dflash2_chain,
    dflash2_chain_stochastic,
    dflash2_lattice,
    sequential_walk,
    sequential_walk_stochastic,
    summarize,
    ubtree_lattice,
    unary_chain,
)
from qwen4.target import (
    CAPTURE_LAYER_INPUT,
    CAPTURE_LAYER_OUTPUT,
    DEFAULT_DRAFT_PATH,
    DEFAULT_TARGET_PATH,
    load_qwen4_text_target,
)


def method_set(name: str) -> list[ReplayMethod]:
    if name == "gate":
        return [
            ReplayMethod("dflash2_b8_chain", "chain", dflash2_chain, block=8),
            ReplayMethod("unary_b8_chain", "chain", unary_chain, block=8),
        ]
    if name == "gate_t1":
        return [
            ReplayMethod("dflash2_b8_chain", "chain", dflash2_chain, block=8),
            ReplayMethod("dflash2_b8_sampled", "chain_stochastic", dflash2_chain_stochastic(), block=8),
        ]
    if name == "headroom":
        methods = [
            ReplayMethod("dflash2_b8_chain", "chain", dflash2_chain, block=8),
            ReplayMethod("dflash2_b16_chain", "chain", dflash2_chain, block=16),
        ]
        for k in (16, 32, 64):
            for budget, width in ((7, 6), (15, 8), (31, 12)):
                methods.append(
                    ReplayMethod(f"dflash2_b8_tree_k{k}_n{budget}", "tree", dflash2_lattice(k), budget, width, block=8)
                )
        for budget, width in ((15, 8), (31, 12)):
            methods.append(
                ReplayMethod(f"dflash2_b16_tree_k32_n{budget}", "tree", dflash2_lattice(32), budget, width, block=16)
            )
        return methods
    if name == "ubtree":
        methods = [ReplayMethod("unary_chain", "chain", unary_chain)]
        for budget, width in ((7, 6), (15, 8), (31, 12), (63, 12)):
            methods.append(ReplayMethod(f"ubtree_n{budget}", "tree", ubtree_lattice(), budget, width))
        return methods
    raise ValueError(name)


def load_draft(path: str, device):
    from specforge.modeling.auto import AutoDraftModel  # noqa: F401  (registers draft classes)
    from specforge.modeling.draft.registry import resolve_draft
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

    raw = json.load(open(os.path.join(path, "config.json")))
    config = Qwen3Config.from_pretrained(path)
    if getattr(config, "num_target_layers", None) is None:
        config.num_target_layers = 40
    cls = resolve_draft(raw["architectures"][0])
    model = cls.from_pretrained(path, config=config, dtype=torch.bfloat16)
    model.config._attn_implementation = "sdpa"
    return model.to(device).eval()


def load_rollouts(path: str, limit: int, suites):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if suites and row.get("suite") not in suites:
                continue
            if len(row["output_ids"]) < 2:
                continue
            rows.append(row)
    if limit:
        rows = rows[:limit]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--target", default=DEFAULT_TARGET_PATH)
    parser.add_argument("--draft", default=DEFAULT_DRAFT_PATH)
    parser.add_argument("--methods", default="gate")
    parser.add_argument("--conventions", nargs="+", default=[CAPTURE_LAYER_OUTPUT])
    parser.add_argument("--suites", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--anchor-chunk", type=int, default=256)
    parser.add_argument(
        "--block-attention", choices=["causal", "bidirectional"], default="causal",
        help="attention inside a draft block (official Qwen4 DFlash-2: is_causal=true)",
    )
    parser.add_argument("--max-response-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--walks", type=int, default=16)
    parser.add_argument("--ngram-device", default=None, help="e.g. cpu to keep the 41 GB PLE table off the GPU")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    target = load_qwen4_text_target(args.target, device=device, ngram_device=args.ngram_device)
    draft = load_draft(args.draft, device)
    methods = method_set(args.methods)
    runners = {}
    for method in methods:
        block = int(method.block or draft.block_size)
        if block not in runners:
            runners[block] = DraftRunner(
                draft,
                target,
                anchor_chunk=args.anchor_chunk,
                block_causal=args.block_attention == "causal",
                block_size=block,
            )
    layer_ids = list(draft.target_layer_ids)
    rows = load_rollouts(args.rollouts, args.limit, args.suites)
    needs_probs = any(m.kind == "chain_stochastic" for m in methods)
    sampling = SamplingSpec(args.temperature, args.top_k, args.top_p)
    tap_layers = sorted(
        {c for convention in args.conventions for c in target.capture_layers(layer_ids, convention)}
    )

    results: dict = collections.defaultdict(lambda: collections.defaultdict(list))
    start = time.time()
    for index, row in enumerate(rows):
        prompt, output = row["prompt_ids"], row["output_ids"]
        if args.max_response_tokens:
            output = output[: args.max_response_tokens]
        input_ids = torch.tensor(prompt + output, dtype=torch.long, device=device)
        final_hidden, taps = target.forward_all_taps(input_ids, tap_layers)
        for convention in args.conventions:
            aux = torch.cat([taps[c] for c in target.capture_layers(layer_ids, convention)], dim=-1)
            replay_accept = {}
            for block, runner in runners.items():
                group = [m for m in methods if int(m.block or draft.block_size) == block]
                replay = runner.replay_sequence(
                    input_ids,
                    aux,
                    len(prompt),
                    group,
                    final_hidden=final_hidden if needs_probs else None,
                    sampling=sampling if needs_probs else None,
                )
                replay_accept.update(replay.accept)
            for method in methods:
                if method.kind == "chain_stochastic":
                    walk = sequential_walk_stochastic(
                        replay_accept[method.name], len(prompt), input_ids.numel(), walks=args.walks, seed=index
                    )
                else:
                    walk = sequential_walk(replay_accept[method.name], len(prompt), input_ids.numel())
                for group in ("all", row.get("suite") or "none", f"{row.get('suite')}/{row.get('category')}"):
                    results[f"{convention}/{method.name}"][group].append(walk)
        del taps, final_hidden
        if (index + 1) % 10 == 0 or index + 1 == len(rows):
            elapsed = time.time() - start
            headline = {
                key: round(summarize({"x": groups["all"]})["x"]["al"], 3) for key, groups in results.items()
            }
            print(f"[{index + 1}/{len(rows)} {elapsed:.0f}s] {headline}", flush=True)

    report = {
        key: {group: summarize({"x": walks})["x"] for group, walks in groups.items()}
        for key, groups in results.items()
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump({"args": vars(args), "report": report}, handle, indent=1)
    for key, groups in report.items():
        print(key, "AL", round(groups["all"]["al"], 4), "rounds", groups["all"]["rounds"])


if __name__ == "__main__":
    main()
