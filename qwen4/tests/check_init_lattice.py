"""The warm-started Qwen4 UBTree lattice equals its source DFlash-2 lattice at every depth (CPU check).

  python -m qwen4.tests.check_init_lattice --init /home/tlwu/ubtree_qwen4/ckpt/init_b16_k64
  python -m qwen4.tests.check_init_lattice --init ckpt/init_dymoo_b16_k64 --assistant /data/models/Qwen4-35B-A3B-DFlash2-dymoo --k 32 --depth 15
"""

from __future__ import annotations

import argparse
import json
import os

import torch
import torch.nn.functional as F

from muse.replay import dflash2_lattice, ubtree_lattice
from qwen4.eval.replay_eval import load_draft
from qwen4.model import DEFAULT_DRAFT_PATH, DEFAULT_TARGET_PATH


class _Target:
    def __init__(self, embed, lm_head):
        self.embed_weight = embed
        self.lm_head = lm_head

    def raw_logits(self, hidden):
        return F.linear(hidden, self.lm_head)


class _Runner:
    def __init__(self, draft, target):
        self.draft = draft
        self.target = target


def load_target_tensors(path: str):
    from safetensors import safe_open

    index = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for name in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        with safe_open(os.path.join(path, index[name]), framework="pt", device="cpu") as handle:
            out[name] = handle.get_tensor(name).float()
    return out["model.language_model.embed_tokens.weight"], out["lm_head.weight"]


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", required=True)
    parser.add_argument("--assistant", default=DEFAULT_DRAFT_PATH, help="the DFlash-2 drafter the init was built from")
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--depth", type=int, default=7, help="draft positions compared (block size - 1)")
    args = parser.parse_args()
    torch.manual_seed(0)
    embed, lm_head = load_target_tensors(DEFAULT_TARGET_PATH)
    target = _Target(embed, lm_head)
    base = load_draft(args.assistant, "cpu").float()
    ubtree = load_draft(args.init, "cpu").float()
    hidden = torch.randn(3, args.depth, embed.shape[1]) * 2.0
    anchors = torch.randint(0, 200000, (3,))
    dfl_scores, dfl_ids = dflash2_lattice(args.k)(_Runner(base, target), hidden, anchors, {})
    ub_scores, ub_ids = ubtree_lattice(args.k)(_Runner(ubtree, target), hidden, anchors, {})
    assert torch.equal(dfl_ids, ub_ids)
    diff = (dfl_scores - ub_scores).abs().max().item()
    print(f"candidate ids equal; max |log-prob diff| over [3, {args.depth}, {args.k}, {args.k}] = {diff:.3e}")
    if diff > 1e-3:
        raise SystemExit("warm start does not reproduce the DFlash-2 lattice")


if __name__ == "__main__":
    main()
