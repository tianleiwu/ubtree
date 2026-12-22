"""Warm-start a UBTree drafter (DFlash 2 backbone + UBTree selector) from a trained NemoChonk DFlash 2 drafter.

The backbone is copied unchanged. The selector copies the DFlash 2 codebooks and hidden projection, adds the
target-embedding factor MLPs as a zero residual and unit per-depth scales, so the initial candidate lattice equals the
DFlash 2 drafter's. ``nemochonk.fold_ubtree`` turns a trained checkpoint back into the DFlash 2 layout.

  python -m nemochonk.init_ubtree --drafter /data/models/NemoChonk-Nano-95B-A7B-DFlash2-B16-v2 --output ckpt/init_ubtree
"""

from __future__ import annotations

import argparse
import copy
import json
import os

import torch


def ubtree_config(dflash2: dict, *, factorizer_width: int, support: int) -> dict:
    config = copy.deepcopy(dflash2)
    dflash = config["dflash_config"]
    dflash["bigram_selector"] = {
        "architecture": "cp",
        "rank": int(dflash["selector_rank"]),
        "candidate_k": int(dflash["selector_top_k"]),
        "training_kl_support_k": int(support),
        "token_factorizer": "codebook_plus_target_embedding_mlp",
        "factorizer_hidden_width": int(factorizer_width),
        "target_embedding_dim": int(config["hidden_size"]),
        "adds_unary_logits": True,
        "unary_logits": "raw_lm_head",
        "teacher_logits": "plain_lm_head",
        "depth_conditioning": "unary_correction_two_scale",
        "hidden_projection_type": "shared",
    }
    config["block_size"] = int(dflash["block_size"])  # sizes the per-depth scales
    config["architectures"] = ["UBTreeDFlash2DraftModel"]
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drafter", required=True, help="DFlash 2 checkpoint directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--factorizer-width", type=int, default=1024)
    parser.add_argument("--support", type=int, default=256, help="candidates of the selector's training KL")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from specforge.modeling.draft.dflash2 import DFlash2DraftModel
    from specforge.modeling.draft.ubtree_dflash2 import UBTreeDFlash2DraftModel
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

    base = DFlash2DraftModel.from_pretrained(
        args.drafter, config=Qwen3Config.from_pretrained(args.drafter), dtype=torch.bfloat16
    )
    source = json.load(open(os.path.join(args.drafter, "config.json")))
    config = ubtree_config(source, factorizer_width=args.factorizer_width, support=args.support)
    torch.manual_seed(args.seed)
    model = UBTreeDFlash2DraftModel(Qwen3Config.from_dict(config)).to(torch.bfloat16)
    report = model.init_from_dflash2(base)
    os.makedirs(args.output, exist_ok=False)
    model.save_pretrained(args.output)
    with open(os.path.join(args.output, "config.json"), "w") as handle:
        json.dump(config, handle, indent=2)
    print(json.dumps({"output": args.output, **report}, indent=1))


if __name__ == "__main__":
    main()
