"""Sequential-replay acceptance-length evaluation on target rollouts.

Example (Gate 0, official DFlash-2, both capture conventions):
  python -m muse.eval.replay_eval --rollouts eval/rollouts_t1.jsonl --methods gate \
      --conventions layer_input layer_output --output reports/gate0.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import time

import torch

from muse.attention import register_muse_fa3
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
    unary_lattice,
)
from muse.target import (
    CAPTURE_LAYER_INPUT,
    CAPTURE_LAYER_OUTPUT,
    DEFAULT_DRAFT_PATH,
    DEFAULT_TARGET_PATH,
    load_muse_text_target,
)


def method_set(name: str, draft) -> list[ReplayMethod]:
    if name == "gate":
        return [
            ReplayMethod("dflash2_chain", "chain", dflash2_chain),
            ReplayMethod("unary_chain", "chain", unary_chain),
        ]
    if name == "gate_t1":
        return [
            ReplayMethod("dflash2_chain", "chain", dflash2_chain),
            ReplayMethod("dflash2_chain_sampled", "chain_stochastic", dflash2_chain_stochastic()),
        ]
    if name == "baseline":
        # Primary baseline: DFlash-2 with 7 draft tokens (block 8); block 16 for reference.
        return [
            ReplayMethod("dflash2_b8_chain", "chain", dflash2_chain, block=8),
            ReplayMethod("dflash2_b8_sampled", "chain_stochastic", dflash2_chain_stochastic(), block=8),
            ReplayMethod("dflash2_b16_chain", "chain", dflash2_chain, block=16),
            ReplayMethod("dflash2_b16_sampled", "chain_stochastic", dflash2_chain_stochastic(), block=16),
        ]
    if name == "dflash2":
        methods = [
            ReplayMethod("dflash2_chain", "chain", dflash2_chain),
            ReplayMethod("unary_chain", "chain", unary_chain),
        ]
        for budget, width in ((15, 8), (31, 12), (63, 12)):
            methods.append(
                ReplayMethod(f"dflash2_tree_k16_b{budget}", "tree", dflash2_lattice(16), budget, width)
            )
        methods.append(ReplayMethod("dflash2_tree_k64_b31", "tree", dflash2_lattice(64), 31, 12))
        methods.append(ReplayMethod("unary_tree_k64_b31", "tree", unary_lattice(64), 31, 12))
        return methods
    if name == "ubtree":
        methods = [ReplayMethod("unary_chain", "chain", unary_chain)]
        for budget, width in ((15, 8), (31, 12), (63, 12)):
            methods.append(ReplayMethod(f"ubtree_b{budget}", "tree", ubtree_lattice(), budget, width))
        return methods
    raise ValueError(name)


def load_draft(path: str, device):
    from specforge.modeling.auto import AutoDraftModel  # noqa: F401  (registers draft classes)
    from specforge.modeling.draft.registry import resolve_draft

    config = json.load(open(os.path.join(path, "config.json")))
    cls = resolve_draft(config["architectures"][0])
    model = cls.from_pretrained(path, dtype=torch.bfloat16)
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
        "--block-attention",
        choices=["auto", "causal", "bidirectional"],
        default="auto",
        help="attention inside a draft block on sliding layers (auto = Muse serving contract: bidirectional)",
    )
    parser.add_argument("--max-response-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0, help="target sampling for stochastic methods")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--walks", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=0, help="inference block for methods without one")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    target = load_muse_text_target(args.target, device=device, attn_implementation=register_muse_fa3())
    draft = load_draft(args.draft, device)
    block_causal = {"auto": None, "causal": True, "bidirectional": False}[args.block_attention]
    methods = method_set(args.methods, draft)
    runners = {}
    for method in methods:
        block = int(method.block or args.block_size or draft.block_size)
        if block not in runners:
            runners[block] = DraftRunner(
                draft, target, anchor_chunk=args.anchor_chunk, block_causal=block_causal, block_size=block
            )
    layer_ids = list(draft.target_layer_ids)
    capture_layers = sorted({i - 1 for i in layer_ids} | set(layer_ids))
    rows = load_rollouts(args.rollouts, args.limit, args.suites)
    needs_probs = any(m.kind == "chain_stochastic" for m in methods)
    sampling = SamplingSpec(args.temperature, args.top_k, args.top_p)

    results: dict = collections.defaultdict(lambda: collections.defaultdict(list))
    start = time.time()
    for index, row in enumerate(rows):
        prompt, output = row["prompt_ids"], row["output_ids"]
        if args.max_response_tokens:
            output = output[: args.max_response_tokens]
        input_ids = torch.tensor(prompt + output, dtype=torch.long, device=device)
        final_hidden, outputs, _ = target.forward_features(
            input_ids[None], capture_layers, CAPTURE_LAYER_OUTPUT
        )
        width = outputs.shape[-1] // len(capture_layers)
        slices = {layer: outputs[0, :, k * width : (k + 1) * width] for k, layer in enumerate(capture_layers)}
        for convention in args.conventions:
            if convention == CAPTURE_LAYER_INPUT:
                aux = torch.cat([slices[i - 1] for i in layer_ids], dim=-1)
            else:
                aux = torch.cat([slices[i] for i in layer_ids], dim=-1)
            replay_accept = {}
            for block, runner in runners.items():
                group = [m for m in methods if int(m.block or args.block_size or draft.block_size) == block]
                replay = runner.replay_sequence(
                    input_ids,
                    aux,
                    len(prompt),
                    group,
                    final_hidden=final_hidden[0] if needs_probs else None,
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
        del outputs, slices, final_hidden
        if (index + 1) % 10 == 0 or index + 1 == len(rows):
            elapsed = time.time() - start
            headline = {
                key: round(summarize({"x": groups["all"]})["x"]["al"], 3)
                for key, groups in results.items()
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
