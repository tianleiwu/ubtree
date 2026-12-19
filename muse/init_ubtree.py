"""Initialize a Muse UBTree draft (DFlash-2 backbone + UBTree selector) from the official assistant.

  python -m muse.init_ubtree --output /home/tlwu/ubtree_muse/ckpt/init --capture layer_output \
      [--token-factorizer codebook_plus_target_embedding_mlp]

The default selector is the paper's (fresh deep target-embedding codebooks). The codebook variant copies
DFlash-2's selector codebooks and hidden projection, so its initial lattice equals DFlash-2's.
"""

from __future__ import annotations

import argparse
import copy
import json
import os

import torch

from muse.target import CAPTURE_CONVENTIONS, DEFAULT_DRAFT_PATH


def build_config(
    assistant_config: dict,
    *,
    capture: str,
    rank: int = 256,
    candidate_k: int = 64,
    support_k: int = 256,
    factorizer_width: int = 1024,
    tree_budget: int = 31,
    tree_width: int = 12,
    token_factorizer: str = "target_embedding_mlp",
) -> dict:
    if capture not in CAPTURE_CONVENTIONS:
        raise ValueError(capture)
    config = copy.deepcopy(assistant_config)
    dflash = config["dflash_config"]
    if token_factorizer == "codebook_plus_target_embedding_mlp":
        rank = int(dflash.get("selector_rank", rank))  # codebooks are copied from the DFlash-2 selector
    for key in ("selector_rank", "selector_top_k"):
        dflash.pop(key, None)
    dflash["target_capture"] = capture
    dflash["bigram_selector"] = {
        "architecture": "cp",
        "rank": rank,
        "candidate_k": candidate_k,
        "training_kl_support_k": support_k,
        "token_factorizer": token_factorizer,
        "factorizer_hidden_width": factorizer_width,
        "target_embedding_dim": config["hidden_size"],
        "target_embedding_source": "target_input_embedding_raw",
        "adds_unary_logits": True,
        "unary_logits": "raw_lm_head",
        "teacher_logits": "muse_multiplier_softcap",
        "depth_conditioning": "unary_correction_two_scale",
        "hidden_projection_type": "shared",
        "tree_builder": "pruned",
        "tree_budget": tree_budget,
        "tree_supertree_width": tree_width,
        "tree_depth_bonus": 0.0,
    }
    config["architectures"] = ["UBTreeDFlash2DraftModel"]
    config["block_size"] = dflash["block_size"]
    config.setdefault("initializer_range", 0.02)
    config["use_cache"] = True
    return config


def initialize(assistant: str, output: str, *, capture: str, seed: int = 42, **selector) -> None:
    from specforge.modeling.draft.dflash2 import DFlash2DraftModel
    from specforge.modeling.draft.ubtree_dflash2 import UBTreeDFlash2DraftModel
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

    if os.path.isdir(output) and os.listdir(output):
        raise ValueError(f"refusing to overwrite non-empty {output}")
    base = DFlash2DraftModel.from_pretrained(assistant, dtype=torch.bfloat16)
    config_dict = build_config(
        json.load(open(os.path.join(assistant, "config.json"))), capture=capture, **selector
    )
    config = Qwen3Config.from_dict(config_dict)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = UBTreeDFlash2DraftModel(config).to(torch.bfloat16)
    report = model.init_from_dflash2(base)
    os.makedirs(output, exist_ok=True)
    model.save_pretrained(output)
    with open(os.path.join(output, "config.json"), "w") as handle:
        json.dump(config_dict, handle, indent=2)
    print(json.dumps({"output": output, **report}, indent=1)[:2000])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assistant", default=DEFAULT_DRAFT_PATH)
    parser.add_argument("--output", required=True)
    parser.add_argument("--capture", required=True, choices=CAPTURE_CONVENTIONS)
    parser.add_argument("--factorizer-width", type=int, default=1024)
    parser.add_argument("--candidate-k", type=int, default=64)
    parser.add_argument(
        "--token-factorizer",
        default="target_embedding_mlp",
        choices=["target_embedding_mlp", "codebook_plus_target_embedding_mlp"],
        help="codebook_plus_target_embedding_mlp warm-starts the selector from DFlash-2's",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    initialize(
        args.assistant,
        args.output,
        capture=args.capture,
        seed=args.seed,
        factorizer_width=args.factorizer_width,
        candidate_k=args.candidate_k,
        token_factorizer=args.token_factorizer,
    )


if __name__ == "__main__":
    main()
