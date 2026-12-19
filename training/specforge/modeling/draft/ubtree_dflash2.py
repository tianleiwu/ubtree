"""UBTree selector on a DFlash-2 backbone.

UBTree's reference proposer is DFlash (v1). Targets that only ship a DFlash-2 drafter (for example
Muse Glimmer 1.5) can warm-start the whole backbone, including DFlash-2's grouped dynamic
convolutions, and swap the DFlash-2 low-rank candidate selector for UBTree's depth-calibrated bigram
selector (deep target-embedding codebooks, optionally on top of DFlash-2's free codebooks, which share
the same CP form). The draft forward pass and parameter names of the backbone are
unchanged, so DFlash-2 checkpoints load directly (minus ``candidate_selector.*``).
"""

from __future__ import annotations

import torch

from .dflash2 import DFlash2DraftModel
from .registry import register_draft
from .ubtree import DFlashHiddenBigramSelector, _selector_config


@register_draft
class UBTreeDFlash2DraftModel(DFlash2DraftModel):
    """DFlash-2 proposer backbone with the UBTree CP selector."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        metadata = _selector_config(config)
        if metadata.get("architecture", "cp") != "cp":
            raise ValueError("UBTree supports the paper's CP selector only")
        if metadata.get("depth_conditioning") != "unary_correction_two_scale":
            raise ValueError("UBTree requires learned depth calibration")
        self.bigram_selector = DFlashHiddenBigramSelector(config)
        self.bigram_selector.reset_parameters(config.initializer_range)

    def _init_draft_head(self, config, dflash_config: dict) -> None:
        # The DFlash-2 candidate selector is replaced by ``bigram_selector``.
        self.candidate_selector = None

    @torch.no_grad()
    def init_from_dflash2(self, dflash2: DFlash2DraftModel) -> dict:
        """Copy every backbone tensor from a DFlash-2 draft; returns the load report.

        With a codebook factorizer, DFlash-2's selector (codebooks and hidden projection) is copied too,
        so the initial UBTree lattice equals DFlash-2's (depth scales are 1, the residual MLPs are 0).
        """

        state = {
            key: value
            for key, value in dflash2.state_dict().items()
            if not key.startswith("candidate_selector.")
        }
        report = self.load_state_dict(state, strict=False)
        expected_missing = {k for k in self.state_dict() if k.startswith("bigram_selector.")}
        if set(report.missing_keys) != expected_missing or report.unexpected_keys:
            raise ValueError(f"unexpected DFlash-2 warm-start state: {report}")
        copied_selector = []
        factorizer = self.bigram_selector.tied_token_factorizer
        if hasattr(factorizer, "predecessor_codebook"):
            source = dflash2.candidate_selector
            pairs = {
                "bigram_selector.tied_token_factorizer.predecessor_codebook": source.predecessor_codebook,
                "bigram_selector.tied_token_factorizer.successor_codebook": source.successor_codebook,
                "bigram_selector.hidden_projection.weight": source.hidden_projection.weight,
            }
            own = dict(self.named_parameters())
            for name, tensor in pairs.items():
                if own[name].shape != tensor.shape:
                    raise ValueError(f"{name}: {tuple(own[name].shape)} vs DFlash-2 {tuple(tensor.shape)}")
                own[name].copy_(tensor)
                copied_selector.append(name)
        missing = sorted(set(report.missing_keys) - set(copied_selector))
        return {"missing": missing, "copied": len(state), "copied_selector": copied_selector}
