"""Text-only Qwen4-35B-A3B target used by replay evaluation, training and data tooling.

Serving contract of the official DFlash-2 drafter (SGLang ``models/qwen4_exp.py`` and ``models/dflash.py``):

* ``Qwen4ExpForConditionalGeneration`` inherits Qwen3-VL's ``set_dflash_layers_to_capture`` (``i -> i + 1``),
  and ``Qwen4ExpModel`` captures the output of ``attn_boundary.prepare`` -- the mixed, normalized input
  of the attention stage -- of decoder layer ``i + 1`` (the final hyper-connection mix when
  ``i + 1 == num_layers``). That is "layer output" in hyper-connection form: ``CAPTURE_LAYER_OUTPUT``.
* Draft block tokens use the raw embedding rows; logits are the plain ``lm_head`` (no softcap).
"""

from __future__ import annotations

from typing import Iterable, Optional

import torch
import torch.nn.functional as F

from qwen4.model import DEFAULT_DRAFT_PATH, DEFAULT_TARGET_PATH, Qwen4Text, load_qwen4_text

__all__ = [
    "CAPTURE_CONVENTIONS",
    "CAPTURE_LAYER_INPUT",
    "CAPTURE_LAYER_OUTPUT",
    "DEFAULT_DRAFT_PATH",
    "DEFAULT_TARGET_PATH",
    "Qwen4TextTarget",
    "load_qwen4_text_target",
]

CAPTURE_LAYER_INPUT = "layer_input"
CAPTURE_LAYER_OUTPUT = "layer_output"
CAPTURE_CONVENTIONS = (CAPTURE_LAYER_INPUT, CAPTURE_LAYER_OUTPUT)


class Qwen4TextTarget:
    """Adapter exposing the interface ``muse.replay`` and the trainers use."""

    def __init__(self, model: Qwen4Text) -> None:
        self.model = model
        self.config = model.cfg

    @property
    def num_layers(self) -> int:
        return self.config.num_layers

    @property
    def device(self) -> torch.device:
        return self.model.device

    @property
    def embed_weight(self) -> torch.Tensor:
        return self.model.embed_weight

    def raw_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.embed_weight)

    def raw_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.model.lm_head_weight)

    def true_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.raw_logits(hidden).float()

    def capture_layers(self, layer_ids: Iterable[int], convention: str) -> list[int]:
        if convention not in CAPTURE_CONVENTIONS:
            raise ValueError(f"unknown capture convention {convention!r}")
        shift = 1 if convention == CAPTURE_LAYER_OUTPUT else 0
        return [int(i) + shift for i in layer_ids]

    @torch.no_grad()
    def forward_features(
        self,
        input_ids: torch.Tensor,
        layer_ids: Iterable[int],
        convention: str,
        **_unused,
    ):
        """``(final [1, L, H], aux [1, L, len(layer_ids) * H], None)`` for one sequence ``[1, L]``."""

        if input_ids.dim() == 2 and input_ids.shape[0] != 1:
            raise ValueError("Qwen4TextTarget runs one sequence at a time")
        captures = self.capture_layers(layer_ids, convention)
        inner = [c for c in captures if c < self.config.num_layers]
        final, taps = self.model.forward(input_ids.reshape(-1), inner)
        parts = [final if c == self.config.num_layers else taps[c] for c in captures]
        aux = torch.cat(parts, dim=-1)
        return final.unsqueeze(0), aux.unsqueeze(0), None

    @torch.no_grad()
    def forward_all_taps(self, input_ids: torch.Tensor, layers: Iterable[int]):
        """Final hidden and the raw tap dict (attention-stage mixed inputs) of ``layers``."""

        inner = [c for c in layers if c < self.config.num_layers]
        final, taps = self.model.forward(input_ids.reshape(-1), inner)
        if self.config.num_layers in set(layers):
            taps[self.config.num_layers] = final
        return final, taps


def load_qwen4_text_target(
    path: str = DEFAULT_TARGET_PATH,
    *,
    device: str | torch.device = "cuda",
    ngram_device: Optional[str | torch.device] = None,
) -> Qwen4TextTarget:
    return Qwen4TextTarget(load_qwen4_text(path, device=device, ngram_device=ngram_device))
