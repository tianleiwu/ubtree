"""Package a trained Muse UBTree drafter as a self-contained model folder.

  python -m muse.scripts.package --checkpoint ckpt/s2/step_0006928 --output /data/models/Muse-Glimmer-1.5-30B-UBTree \
      --profile bs1=63:16:0.5 --profile bs4=31:12:0.5 [--eval-summaries reports/final/*.json]

Writes ``model.safetensors`` (BF16), ``config.json`` (with ``dflash_config.bigram_selector.inference_profiles``),
``ubtree_factor_tables.safetensors`` (materialized predecessor/successor tables for engines that do not run the
factor MLPs at load time), the assistant's LICENSE / USAGE_POLICY, and evaluation summaries under ``eval/``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

import torch

from muse.target import DEFAULT_DRAFT_PATH, DEFAULT_TARGET_PATH


def parse_profile(text: str) -> tuple[str, dict]:
    name, values = text.split("=", 1)
    budget, width, tau = values.split(":")
    return name, {"tree_budget": int(budget), "tree_supertree_width": int(width), "tail_temperature": float(tau)}


def materialize_tables(checkpoint: str, target_path: str, device: str = "cuda", load_draft=None) -> dict:
    from safetensors import safe_open

    if load_draft is None:
        from muse.eval.replay_eval import load_draft

    draft = load_draft(checkpoint, torch.device(device))
    with safe_open(_embedding_file(target_path), "pt") as handle:
        embedding = handle.get_tensor(_embedding_key(target_path)).to(device, torch.bfloat16)
    selector = draft.bigram_selector
    selector.materialize_factor_cache(embedding)
    factorizer = selector.tied_token_factorizer
    return {
        "predecessor_table": factorizer._predecessor_cache.to(torch.bfloat16).cpu().contiguous(),
        "successor_table": factorizer._successor_cache.to(torch.bfloat16).cpu().contiguous(),
    }


def _embedding_key(target_path: str) -> str:
    index = json.load(open(os.path.join(target_path, "model.safetensors.index.json")))
    keys = [k for k in index["weight_map"] if k.endswith("embed_tokens.weight") and "language_model" in k]
    if len(keys) != 1:
        raise ValueError(f"cannot locate the target text embedding: {keys}")
    return keys[0]


def _embedding_file(target_path: str) -> str:
    index = json.load(open(os.path.join(target_path, "model.safetensors.index.json")))
    return os.path.join(target_path, index["weight_map"][_embedding_key(target_path)])


def main(description: str = __doc__, assistant: str = DEFAULT_DRAFT_PATH, target: str = DEFAULT_TARGET_PATH,
         load_draft=None) -> None:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--profile", action="append", default=[], help="name=budget:width:tail_temperature")
    parser.add_argument("--default-profile", default="bs1")
    parser.add_argument("--assistant", default=assistant)
    parser.add_argument("--target", default=target)
    parser.add_argument("--eval-summaries", nargs="*", default=[])
    parser.add_argument("--skip-tables", action="store_true")
    parser.add_argument("--device", default="cuda", help="device for materializing the factor tables")
    args = parser.parse_args()

    from safetensors.torch import save_file

    os.makedirs(args.output, exist_ok=True)
    shutil.copy2(os.path.join(args.checkpoint, "model.safetensors"), os.path.join(args.output, "model.safetensors"))
    config = json.load(open(os.path.join(args.checkpoint, "config.json")))
    selector = config["dflash_config"]["bigram_selector"]
    profiles = dict(parse_profile(p) for p in args.profile)
    if profiles:
        selector["inference_profiles"] = profiles
        default = profiles[args.default_profile]
        selector["tree_budget"] = default["tree_budget"]
        selector["tree_supertree_width"] = default["tree_supertree_width"]
        selector["tail_temperature"] = default["tail_temperature"]
    with open(os.path.join(args.output, "config.json"), "w") as handle:
        json.dump(config, handle, indent=2)
    for name in ("LICENSE", "USAGE_POLICY.md"):
        source = os.path.join(args.assistant, name)
        if os.path.exists(source):
            shutil.copy2(source, os.path.join(args.output, name))
    if not args.skip_tables:
        tables = materialize_tables(args.checkpoint, args.target, args.device, load_draft)
        save_file(tables, os.path.join(args.output, "ubtree_factor_tables.safetensors"))
    if args.eval_summaries:
        os.makedirs(os.path.join(args.output, "eval"), exist_ok=True)
        for path in args.eval_summaries:
            shutil.copy2(path, os.path.join(args.output, "eval", os.path.basename(path)))
    print(f"packaged {args.checkpoint} -> {args.output}")


if __name__ == "__main__":
    main()
