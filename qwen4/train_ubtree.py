"""FSDP2 trainer for the Qwen4 UBTree drafter with a frozen, colocated Qwen4-35B-A3B target.

Same recipe as ``muse.train_ubtree`` (forward KL from the T=1 target to the selector over the proposer's top-256
candidates + 0.1 x proposer CE, replicated selector, length-grouped batches), with the Qwen4 text target
(``qwen4.model``: taps = attention-stage mixes of layers ``i + 1``) and the official drafter's attention:
causal inside the block, sliding window 2048 on the context.

  torchrun --nproc-per-node 8 -m qwen4.train_ubtree --init ckpt/init_b16_k64 --data data/train_packed --output ckpt/s2
"""

from __future__ import annotations

import torch

from muse import train_ubtree as base
from qwen4.target import DEFAULT_TARGET_PATH, load_qwen4_text_target


class Qwen4Trainer(base.Trainer):
    block_causal = True

    def _load_target(self):
        return load_qwen4_text_target(
            self.args.target, device=self.device, ngram_device=self.args.ngram_device or None
        )

    def _load_draft_model(self, path: str):
        from specforge.modeling.draft.ubtree_dflash2 import UBTreeDFlash2DraftModel
        from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

        config = Qwen3Config.from_pretrained(path)
        if getattr(config, "num_target_layers", None) is None:
            config.num_target_layers = 40
        return UBTreeDFlash2DraftModel.from_pretrained(path, config=config, dtype=torch.float32)


def parse_args(argv=None):
    parser = base.build_parser()
    parser.set_defaults(target=DEFAULT_TARGET_PATH)
    parser.add_argument("--ngram-device", default="", help="device of the 41 GB PLE n-gram table (default: GPU)")
    return parser.parse_args(argv)


def main() -> None:
    base.main(Qwen4Trainer, parse_args())


if __name__ == "__main__":
    main()
