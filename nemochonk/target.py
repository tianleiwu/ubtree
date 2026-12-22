"""NemoChonk target adapter for the drafter trainer and the teacher-forced evaluation.

DFlash taps are wide-residual readouts (``nemochonk.model``): layer ids in ``target_layer_ids`` name the mixer
inputs of those checkpoint layers, and ``FINAL`` (72) names the final readout that feeds the LM head. The ONNX target
exposes the same tensors as ``aux_hidden_states``.
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F

from nemochonk.model import DEFAULT_TARGET_PATH, FINAL, NemoChonkText

CAPTURE_READOUT = "readout"


class NemoChonkTarget:
    def __init__(self, model: NemoChonkText) -> None:
        self.model = model

    @property
    def device(self) -> torch.device:
        return self.model.device

    @property
    def embed_weight(self) -> torch.Tensor:
        return self.model.embed_weight

    @property
    def lm_head_weight(self) -> torch.Tensor:
        return self.model.lm_head_weight

    def raw_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.embed_weight)

    def raw_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Differentiable BF16 logits of draft hidden states (the frozen target LM head)."""
        return F.linear(hidden, self.lm_head_weight)

    @torch.no_grad()
    def true_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """FP32 target logits (FP32 accumulation and output) of target hidden states."""
        return self.model.logits(hidden)

    @torch.no_grad()
    def forward_features(self, input_ids: torch.Tensor, layer_ids: Iterable[int], convention: str = CAPTURE_READOUT, **_):
        """``(final [1, L, H], aux [1, L, len(layer_ids) * H], None)`` for one sequence ``[1, L]``."""
        if convention != CAPTURE_READOUT:
            raise ValueError(f"NemoChonk taps are readouts, got convention {convention!r}")
        layer_ids = [int(i) for i in layer_ids]
        final, taps = self.model.forward(input_ids.reshape(-1), capture=layer_ids)
        aux = torch.cat([final if i == FINAL else taps[i] for i in layer_ids], dim=-1)
        return final.unsqueeze(0), aux.unsqueeze(0), None


def load_nemochonk_target(path: str = DEFAULT_TARGET_PATH, device="cuda") -> NemoChonkTarget:
    return NemoChonkTarget(NemoChonkText(path, device=device))
