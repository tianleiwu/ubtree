"""Writes randomly initialized UBTree drafters for Qwen4-35B-A3B.

  python -m qwen4.scratch.init --arch control --block 8 --output ckpt/init_control_b8
"""

from __future__ import annotations

import argparse
import json
import os

import torch

BASE_TAPS = [19, 23, 27, 31, 35]
WIDE_TAPS = [3, 11, 19, 23, 27, 31, 35, 38]  # the served graph mixes the final layer for the last prompt rows only
ARCHS = {
    "control": {},
    "taps": {"taps": WIDE_TAPS},
    "selector": {"rank": 512, "hidden_context": 2},
    "layers4": {"layers": 4},
    "layers7": {"layers": 7},
    "noconv6": {"layers": 6, "no_conv": True},
    "longwin": {"full_layers": [1, 3], "long_window": 7680},
    "kvread": {"readers": {1: 31, 3: 39}},
    "kvread4": {"readers": {1: 27, 2: 31, 3: 35, 4: 39}},
    # combinations for the finalists
    "taps_kvread": {"taps": WIDE_TAPS, "readers": {1: 31, 3: 39}},
    "taps_kvread_early": {"taps": WIDE_TAPS, "readers": {0: 31, 2: 39}},
    "taps_kvread_sel": {"taps": WIDE_TAPS, "readers": {1: 31, 3: 39}, "rank": 512, "hidden_context": 2},
    "taps_kvread4": {"taps": WIDE_TAPS, "readers": {1: 27, 2: 31, 3: 35, 4: 39}},
    "kvread_early": {"readers": {0: 31, 2: 39}},
    "taps_kvread3_l6": {"taps": WIDE_TAPS, "layers": 6, "readers": {1: 31, 3: 35, 5: 39}},
    "taps_kvread3": {"taps": WIDE_TAPS, "readers": {1: 31, 2: 35, 3: 39}},
    "taps_selector": {"taps": WIDE_TAPS, "rank": 512, "hidden_context": 2},
    "taps_layers7": {"taps": WIDE_TAPS, "layers": 7},
    "taps_layers4": {"taps": WIDE_TAPS, "layers": 4},
}


def make_config(arch: str, block: int) -> dict:
    a = ARCHS[arch]
    layers = a.get("layers", 5)
    full = set(a.get("full_layers", ()))
    rope = {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default"}
    return {
        "architectures": ["UBTreeDFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": layers,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 248320,
        "draft_vocab_size": 248320,
        "max_position_embeddings": 1048576,
        "initializer_range": 0.02,
        "tie_word_embeddings": False,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "is_causal": True,
        "layer_types": ["full_attention" if i in full else "sliding_attention" for i in range(layers)],
        "sliding_window": 2048,
        "use_sliding_window": True,
        "max_window_layers": layers,
        "rope_theta": 10000000,
        "rope_parameters": rope,
        "block_size": block,
        "num_target_layers": 40,
        "has_embed_tokens": False,
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        "dflash_config": {
            "arch": arch,
            "block_size": block,
            "target_layer_ids": a.get("taps", BASE_TAPS),
            "num_target_layers": 40,
            "mask_token_id": 248077,
            "mask_token": "<|MASK|>",
            "attention_mode": "gqa",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "feature_tap_mode": "attn_mix",
            "target_capture": "layer_output",
            **({"no_conv": True} if a.get("no_conv") else {}),
            **({"long_window": a["long_window"]} if "long_window" in a else {}),
            **({"kv_reader_layers": {str(k): v for k, v in a["readers"].items()}} if "readers" in a else {}),
            "bigram_selector": {
                "architecture": "cp",
                "rank": a.get("rank", 256),
                "hidden_context": a.get("hidden_context", 1),
                "candidate_k": 16,
                "training_kl_support_k": 256,
                "token_factorizer": "codebook_plus_target_embedding_mlp",
                "factorizer_hidden_width": 1024,
                "target_embedding_dim": 2048,
                "target_embedding_source": "target_input_embedding_raw",
                "adds_unary_logits": True,
                "unary_logits": "raw_lm_head",
                "teacher_logits": "plain_lm_head",
                "depth_conditioning": "unary_correction_two_scale",
                "hidden_projection_type": "shared",
                "tree_builder": "pruned",
                "tree_budget": 7,
                "tree_supertree_width": 7,
                "tree_depth_bonus": 0.0,
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=sorted(ARCHS), required=True)
    parser.add_argument("--block", type=int, default=8)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    from safetensors.torch import save_file
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

    from qwen4.scratch.model import ScratchDraftModel

    torch.manual_seed(args.seed)
    cfg = make_config(args.arch, args.block)
    model = ScratchDraftModel(Qwen3Config.from_dict(cfg))
    os.makedirs(args.output, exist_ok=True)
    tensors = {k: v.detach().to(torch.bfloat16).contiguous().clone() for k, v in model.state_dict().items()}
    save_file(tensors, os.path.join(args.output, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(args.output, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"{args.output}: {sum(v.numel() for v in tensors.values()) / 1e6:.1f}M params")


if __name__ == "__main__":
    main()
