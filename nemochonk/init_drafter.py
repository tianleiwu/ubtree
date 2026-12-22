"""Write a randomly initialized DFlash-2 drafter for NemoChonk-Nano-95B-A7B (training from scratch).

Architectures (all: hidden 3072 = target, 5 Qwen3-style layers, SWA 2048 on every layer, block 16 causal inside the
block, grouped dynamic convs k=2 g=16, CandidateSelector rank 256 / top-K 32, taps = readouts 5/21/39/57 + final):

  A  lite  MLP 6144, 16 q / 2 kv heads    (KV 5,120 B/token BF16)
  B  base  MLP 9216, 24 q / 2 kv heads    (KV 5,120 B/token BF16)
  C  wide  MLP 12288, 24 q / 4 kv heads   (KV 10,240 B/token BF16)

  python -m nemochonk.init_drafter --arch B --output /home/tlwu/ubtree_nemochonk/ckpt/init_B
"""

from __future__ import annotations

import argparse
import json
import os

import torch

ARCHS = {
    "A": dict(intermediate_size=6144, num_attention_heads=16, num_key_value_heads=2),
    "B": dict(intermediate_size=9216, num_attention_heads=24, num_key_value_heads=2),
    "C": dict(intermediate_size=12288, num_attention_heads=24, num_key_value_heads=4),
}
TAPS = [5, 21, 39, 57, 72]
MASK_TOKEN_ID = 999  # <SPECIAL_999>, never produced by the tokenizer


def make_config(arch: str, block: int = 16, window: int = 2048, layers: int = 5, top_k: int = 32) -> dict:
    a = ARCHS[arch]
    return {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 3072,
        "intermediate_size": a["intermediate_size"],
        "num_hidden_layers": layers,
        "num_attention_heads": a["num_attention_heads"],
        "num_key_value_heads": a["num_key_value_heads"],
        "head_dim": 128,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "vocab_size": 262144,
        "max_position_embeddings": 1048576,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "initializer_range": 0.02,
        "tie_word_embeddings": False,
        "is_causal": True,
        "num_target_layers": 72,
        "sliding_window": window,
        "use_sliding_window": True,
        "max_window_layers": layers,
        "layer_types": ["sliding_attention"] * layers,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 11,
        "dtype": "bfloat16",
        "dflash_config": {
            "block_size": block,
            "mask_token_id": MASK_TOKEN_ID,
            "target_layer_ids": TAPS,
            "tap_mode": "readout",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": top_k,
            "arch": arch,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=sorted(ARCHS), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    from safetensors.torch import save_file
    from specforge.modeling.draft.dflash2 import DFlash2DraftModel
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

    torch.manual_seed(args.seed)
    cfg = make_config(args.arch)
    config = Qwen3Config(**cfg)
    model = DFlash2DraftModel(config)
    os.makedirs(args.output, exist_ok=True)
    tensors = {k: v.detach().to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, os.path.join(args.output, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(args.output, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    total = sum(v.numel() for v in tensors.values())
    print(f"{args.output}: {total / 1e6:.1f}M params")
    for k, v in list(tensors.items())[:6]:
        print(" ", k, tuple(v.shape))


if __name__ == "__main__":
    main()
