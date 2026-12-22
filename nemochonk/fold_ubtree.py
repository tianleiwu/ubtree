"""Fold a trained UBTree checkpoint into the DFlash 2 layout.

Token factors ``codebook[t] + MLP(target_embedding[t])`` are constant after training, so they become the
``candidate_selector`` codebooks. The per-depth scales of ``score = alpha_d * unary + lambda_d * transition`` go to
``dflash_config.selector_unary_scale`` / ``selector_transition_scale``. The result has the size and run-time cost of
the DFlash 2 drafter and is what evaluation, export and release use.

  python -m nemochonk.fold_ubtree --checkpoint ckpt/ubtree/step_0003000 --output <dir>
"""

from __future__ import annotations

import argparse
import copy
import json
import os

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from nemochonk.target import DEFAULT_TARGET_PATH

PREFIX = "bigram_selector."


def target_embedding(target: str) -> torch.Tensor:
    index = [f for f in sorted(os.listdir(target)) if f.endswith(".safetensors")]
    for name in index:
        with safe_open(os.path.join(target, name), framework="pt") as f:
            for key in ("tok_embeddings.weight", "model.embed_tokens.weight"):
                if key in f.keys():  # noqa: SIM118
                    return f.get_tensor(key)
    raise ValueError(f"no token embedding in {target}")


@torch.no_grad()
def fold(state: dict, config: dict, embedding: torch.Tensor) -> tuple[dict, dict]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    selector = {k[len(PREFIX):]: v.to(device).float() for k, v in state.items() if k.startswith(PREFIX)}
    out = {k: v for k, v in state.items() if not k.startswith(PREFIX)}
    rows = embedding.to(device).float()
    for role in ("predecessor", "successor"):
        mlp = f"tied_token_factorizer.{role}_mlp."
        residual = torch.nn.functional.silu(rows @ selector[mlp + "input_projection.weight"].T)
        table = selector[f"tied_token_factorizer.{role}_codebook"] + residual @ selector[mlp + "output_projection.weight"].T
        out[f"candidate_selector.{role}_codebook"] = table.to(torch.bfloat16).cpu().contiguous()
    out["candidate_selector.hidden_projection.weight"] = state[PREFIX + "hidden_projection.weight"]
    config = copy.deepcopy(config)
    config["architectures"] = ["DFlash2DraftModel"]
    config.pop("block_size", None)
    dflash = config["dflash_config"]
    dflash["selector_top_k"] = int(dflash.pop("bigram_selector")["candidate_k"])
    for name, key in (("selector_unary_scale", "unary_log_scale"), ("selector_transition_scale", "correction_log_scale")):
        dflash[name] = [round(float(v), 6) for v in selector[f"depth_conditioner.{key}"].exp()]
    return out, config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target", default=DEFAULT_TARGET_PATH)
    args = parser.parse_args()
    config = json.load(open(os.path.join(args.checkpoint, "config.json")))
    state, config = fold(load_file(os.path.join(args.checkpoint, "model.safetensors")), config, target_embedding(args.target))
    os.makedirs(args.output, exist_ok=True)
    save_file(state, os.path.join(args.output, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(args.output, "config.json"), "w") as handle:
        json.dump(config, handle, indent=2)
    print(json.dumps({k: v for k, v in config["dflash_config"].items() if k.endswith("_scale")}))


if __name__ == "__main__":
    main()
