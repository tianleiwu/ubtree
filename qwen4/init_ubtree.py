"""Initialize the Qwen4 UBTree draft (DFlash-2 backbone + UBTree selector) from the official B8 DFlash-2 drafter.

  python -m qwen4.init_ubtree --output /home/tlwu/ubtree_qwen4/ckpt/init_b16_k64 --block-size 16

The backbone (5 sliding-window layers, grouped dynamic convolutions, ``fc``/``hidden_norm``) is copied as is;
its parameters do not depend on the block size, so a B16 draft starts from the B8 weights and learns depths
8..15 in training. With ``codebook_plus_target_embedding_mlp`` the selector copies DFlash-2's codebooks and
hidden projection (zero-initialized residual MLPs, unit depth scales), so at depths 1..7 the initial UBTree
lattice equals DFlash-2's.
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from muse.init_ubtree import build_config
from qwen4.target import CAPTURE_CONVENTIONS, CAPTURE_LAYER_OUTPUT, DEFAULT_DRAFT_PATH


def build_qwen4_config(assistant_config: dict, *, block_size: int, num_target_layers: int = 40, **selector) -> dict:
    config = build_config(assistant_config, capture=selector.pop("capture", CAPTURE_LAYER_OUTPUT), **selector)
    config["dflash_config"]["block_size"] = int(block_size)
    config["block_size"] = int(block_size)
    config["dflash_config"]["bigram_selector"]["teacher_logits"] = "plain_lm_head"
    config["is_causal"] = bool(assistant_config.get("is_causal", True))
    # The official config leaves these null; SpecForge evaluates its target-layer default eagerly.
    config["num_target_layers"] = int(num_target_layers)
    config["dflash_config"]["num_target_layers"] = int(num_target_layers)
    return config


def load_dflash2(assistant: str, dtype=torch.bfloat16, num_target_layers: int = 40):
    """The official drafter through SpecForge (``num_target_layers`` filled in)."""

    from specforge.modeling.auto import AutoDraftModel  # noqa: F401  (registers draft classes)
    from specforge.modeling.draft.dflash2 import DFlash2DraftModel
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

    config = Qwen3Config.from_pretrained(assistant)
    if getattr(config, "num_target_layers", None) is None:
        config.num_target_layers = num_target_layers
    return DFlash2DraftModel.from_pretrained(assistant, config=config, dtype=dtype)


def initialize(assistant: str, output: str, *, block_size: int, seed: int = 42, **selector) -> None:
    from specforge.modeling.draft.ubtree_dflash2 import UBTreeDFlash2DraftModel
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

    if os.path.isdir(output) and os.listdir(output):
        raise ValueError(f"refusing to overwrite non-empty {output}")
    base = load_dflash2(assistant)
    config_dict = build_qwen4_config(
        json.load(open(os.path.join(assistant, "config.json"))), block_size=block_size, **selector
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
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--capture", default=CAPTURE_LAYER_OUTPUT, choices=CAPTURE_CONVENTIONS)
    parser.add_argument("--factorizer-width", type=int, default=1024)
    parser.add_argument("--candidate-k", type=int, default=64)
    parser.add_argument(
        "--token-factorizer",
        default="codebook_plus_target_embedding_mlp",
        choices=["target_embedding_mlp", "codebook_plus_target_embedding_mlp"],
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    initialize(
        args.assistant,
        args.output,
        block_size=args.block_size,
        seed=args.seed,
        capture=args.capture,
        factorizer_width=args.factorizer_width,
        candidate_k=args.candidate_k,
        token_factorizer=args.token_factorizer,
    )


if __name__ == "__main__":
    main()
