"""UBTree unigram proposer and rank-factorized bigram selector.

The proposer is the existing DFlash architecture (not DFlash2). The selector
adds deep target-embedding codebooks and independent positive depth scales.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .dflash import DFlashDraftModel
from .registry import register_draft
from .ubtree_components import (
    CodebookResidualTokenFactorizer,
    DepthScoreConditioner,
    TargetEmbeddingTokenFactorizer,
)

# "target_embedding_mlp": the paper's deep codebooks. "codebook_plus_target_embedding_mlp": free
# codebooks (warm-startable from a DFlash-2 selector) plus the deep factors as a residual.
TOKEN_FACTORIZERS = {
    "target_embedding_mlp": TargetEmbeddingTokenFactorizer,
    "codebook_plus_target_embedding_mlp": CodebookResidualTokenFactorizer,
}


def _selector_config(config) -> dict:
    dflash_config = getattr(config, "dflash_config", None) or {}
    selector = dflash_config.get("bigram_selector")
    if not isinstance(selector, dict):
        raise ValueError("DFlash hidden-bigram checkpoint has no selector metadata.")
    return selector


def _positive_int(metadata: dict, name: str) -> int:
    value = int(metadata.get(name, 0))
    if value <= 0:
        raise ValueError(
            f"DFlash bigram selector {name} must be positive, got {value}."
        )
    return value


class DFlashHiddenBigramSelector(nn.Module):
    """CP correction + proposer unary logits with positive depth calibration.

    Parameter names match the academic CP/S1/S3 checkpoint. Experimental
    factorization and depth-projection ablations are deliberately unsupported.
    """

    def __init__(self, config):
        super().__init__()
        metadata = _selector_config(config)
        factorizer_type = metadata.get("token_factorizer")
        if factorizer_type not in TOKEN_FACTORIZERS:
            raise ValueError(f"UBTree token_factorizer must be one of {sorted(TOKEN_FACTORIZERS)}")
        expected = {
            "architecture": "cp",
            "depth_conditioning": "unary_correction_two_scale",
            "hidden_projection_type": "shared",
            "adds_unary_logits": True,
        }
        for key, value in expected.items():
            if (
                metadata.get(
                    key,
                    (
                        value
                        if key in {"architecture", "hidden_projection_type"}
                        else None
                    ),
                )
                != value
            ):
                raise ValueError(f"UBTree requires {key}={value!r}")
        self.rank = _positive_int(metadata, "rank")
        self.candidate_k = _positive_int(metadata, "candidate_k")
        if self.candidate_k > config.vocab_size:
            raise ValueError("candidate_k cannot exceed the vocabulary size")
        self.adds_unary_logits = True
        self.hidden_projection = nn.Linear(config.hidden_size, self.rank, bias=False)
        self.tied_token_factorizer = TOKEN_FACTORIZERS[factorizer_type](
            embedding_size=int(
                metadata.get("target_embedding_dim", config.hidden_size)
            ),
            hidden_size=_positive_int(metadata, "factorizer_hidden_width"),
            rank=self.rank,
            vocab_size=config.vocab_size,
        )
        self.depth_conditioner = DepthScoreConditioner(config.block_size - 1)

    def reset_parameters(self, initializer_range):
        nn.init.normal_(self.hidden_projection.weight, std=initializer_range)
        self.tied_token_factorizer.reset_parameters(initializer_range)
        self.depth_conditioner.reset_parameters()

    def train(self, mode=True):
        if mode:
            self.tied_token_factorizer.clear_cache()
        return super().train(mode)

    def project_hidden(self, hidden, depth_ids=None):
        return self.hidden_projection(hidden)

    def predecessor_factors(self, token_ids, *, target_embedding_weight=None):
        return self.tied_token_factorizer.factors(
            token_ids, role="predecessor", embedding_weight=target_embedding_weight
        )

    def successor_factors(self, token_ids, *, target_embedding_weight=None):
        return self.tied_token_factorizer.factors(
            token_ids, role="successor", embedding_weight=target_embedding_weight
        )

    def materialize_factor_cache(self, target_embedding_weight):
        self.tied_token_factorizer.materialize_cache(target_embedding_weight)

    def depth_scale_values(self):
        return self.depth_conditioner.scale_values()

    def _combine_candidate_logits(
        self,
        correction: torch.Tensor,
        unary_candidate_logits: Optional[torch.Tensor],
        depth_ids: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:
        if not self.adds_unary_logits:
            return correction
        if unary_candidate_logits is None:
            raise ValueError(
                "DFlash residual selector requires unary candidate logits."
            )
        if tuple(unary_candidate_logits.shape) != tuple(correction.shape):
            raise ValueError("DFlash unary and correction candidate shapes must match.")
        if self.depth_conditioner is None:
            return unary_candidate_logits.float() + correction.float()
        alpha, lam = self.depth_conditioner.scales(
            dtype=correction.dtype, device=correction.device
        )
        if depth_ids is None:
            positions = int(correction.shape[-2])
            if positions > self.depth_conditioner.num_positions:
                raise ValueError(
                    "DFlash S3 supports at most "
                    f"{self.depth_conditioner.num_positions} positions, got {positions}."
                )
            alpha = alpha[:positions]
            lam = lam[:positions]
            view = [1] * correction.ndim
            view[-2] = positions
            alpha = alpha.view(view)
            lam = lam.view(view)
        else:
            if tuple(depth_ids.shape) != tuple(correction.shape[:-1]):
                raise ValueError(
                    "DFlash S3 depth_ids shape must match candidate leading shape: "
                    f"expected {tuple(correction.shape[:-1])}, got "
                    f"{tuple(depth_ids.shape)}."
                )
            if depth_ids.dtype not in (
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            ):
                raise ValueError("DFlash S3 depth_ids must use an integer dtype.")
            depth_ids = depth_ids.to(device=correction.device, dtype=torch.long)
            flat_depth_ids = depth_ids.reshape(-1)
            try:
                selected_alpha = alpha.index_select(0, flat_depth_ids)
            except (IndexError, RuntimeError) as error:
                raise ValueError(
                    "DFlash S3 depth_ids must be in [0, "
                    f"{self.depth_conditioner.num_positions - 1}]."
                ) from error
            alpha = selected_alpha.reshape(depth_ids.shape).unsqueeze(-1)
            lam = (
                lam.index_select(0, flat_depth_ids)
                .reshape(depth_ids.shape)
                .unsqueeze(-1)
            )
        return alpha * unary_candidate_logits.to(correction.dtype) + lam * correction

    def _combine_edge_logits(
        self,
        correction: torch.Tensor,
        unary_candidate_logits: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not self.adds_unary_logits:
            return correction
        if unary_candidate_logits is None:
            raise ValueError("DFlash residual edge scoring requires unary logits.")
        if correction.ndim != 3 or unary_candidate_logits.ndim != 2:
            raise ValueError("DFlash edge correction/unary tensors must be rank 3/2.")
        if (
            correction.shape[0] != unary_candidate_logits.shape[0]
            or correction.shape[-1] != unary_candidate_logits.shape[-1]
        ):
            raise ValueError("DFlash edge correction/unary shapes are incompatible.")
        unary = unary_candidate_logits[:, None, :].to(correction.dtype)
        if self.depth_conditioner is None:
            return unary + correction
        positions = int(correction.shape[0])
        if positions > self.depth_conditioner.num_positions:
            raise ValueError(
                "DFlash S3 supports at most "
                f"{self.depth_conditioner.num_positions} positions, got {positions}."
            )
        alpha, lam = self.depth_conditioner.scales(
            dtype=correction.dtype, device=correction.device
        )
        alpha = alpha[:positions]
        lam = lam[:positions]
        return alpha[:, None, None] * unary + lam[:, None, None] * correction

    def score_candidates(
        self,
        hidden: torch.Tensor,
        predecessor_ids: torch.LongTensor,
        candidate_ids: torch.LongTensor,
        *,
        unary_candidate_logits: Optional[torch.Tensor] = None,
        target_embedding_weight: Optional[torch.Tensor] = None,
        depth_ids: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:
        """Add a predecessor-conditioned CP correction to admitted unary logits."""

        gate = self.project_hidden(hidden, depth_ids=depth_ids)
        state = gate * self.predecessor_factors(
            predecessor_ids, target_embedding_weight=target_embedding_weight
        )
        successor = self.successor_factors(
            candidate_ids, target_embedding_weight=target_embedding_weight
        )
        correction = torch.einsum("...r,...kr->...k", state, successor)
        return self._combine_candidate_logits(
            correction, unary_candidate_logits, depth_ids=depth_ids
        )

    def build_edge_logits(
        self,
        hidden: torch.Tensor,
        anchor_token: torch.LongTensor,
        candidate_ids: torch.LongTensor,
        *,
        unary_candidate_logits: Optional[torch.Tensor] = None,
        target_embedding_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Precompute every candidate-lattice edge in one tensor program.

        ``hidden`` is ``[depth, D]`` and ``candidate_ids`` is ``[depth, K]``.
        Row zero uses the committed anchor as its sole real predecessor.  At
        later depths every token in the previous position's candidate set is
        a possible predecessor.  The returned tensor is ``[depth, K, K]``;
        only predecessor row zero is meaningful at depth zero.
        """

        if hidden.ndim != 2 or candidate_ids.ndim != 2:
            raise ValueError("hidden and candidate_ids must be rank-2 tensors.")
        if hidden.shape[0] != candidate_ids.shape[0]:
            raise ValueError("hidden and candidate depth dimensions must match.")
        depth, candidate_k = candidate_ids.shape
        if depth <= 0:
            raise ValueError("DFlash bigram edge tables require positive depth.")
        if candidate_k != self.candidate_k:
            raise ValueError(
                f"Expected candidate_k={self.candidate_k}, got {candidate_k}."
            )
        anchor_row = anchor_token.reshape(1, 1).expand(1, candidate_k)
        predecessor_ids = torch.cat((anchor_row, candidate_ids[:-1]), dim=0)
        gate = self.project_hidden(hidden)
        states = (
            self.predecessor_factors(
                predecessor_ids, target_embedding_weight=target_embedding_weight
            )
            * gate[:, None, :]
        )
        successors = self.successor_factors(
            candidate_ids, target_embedding_weight=target_embedding_weight
        )
        correction = torch.einsum("tpr,tkr->tpk", states, successors)
        return self._combine_edge_logits(correction, unary_candidate_logits)

    def build_edge_log_probs(
        self,
        hidden: torch.Tensor,
        anchor_token: torch.LongTensor,
        candidate_ids: torch.LongTensor,
        *,
        unary_candidate_logits: Optional[torch.Tensor] = None,
        target_embedding_weight: Optional[torch.Tensor] = None,
    ) -> list[torch.Tensor]:
        log_probs = self.build_edge_log_prob_tensor(
            hidden,
            anchor_token,
            candidate_ids,
            unary_candidate_logits=unary_candidate_logits,
            target_embedding_weight=target_embedding_weight,
        )
        return [
            log_probs[0, :1],
            *[log_probs[t] for t in range(1, log_probs.shape[0])],
        ]

    def build_edge_log_prob_tensor(
        self,
        hidden: torch.Tensor,
        anchor_token: torch.LongTensor,
        candidate_ids: torch.LongTensor,
        *,
        unary_candidate_logits: Optional[torch.Tensor] = None,
        target_embedding_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return the dense edge lattice used by the optimized CPU builder."""

        logits = self.build_edge_logits(
            hidden,
            anchor_token,
            candidate_ids,
            unary_candidate_logits=unary_candidate_logits,
            target_embedding_weight=target_embedding_weight,
        )
        return torch.log_softmax(logits.float(), dim=-1)


@register_draft
class UBTreeDraftModel(DFlashDraftModel):
    """DFlash proposer with the checkpoint-compatible UBTree CP selector."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        metadata = _selector_config(config)
        if metadata.get("architecture", "cp") != "cp":
            raise ValueError("UBTree supports the paper's CP selector only")
        if metadata.get("hidden_projection_type", "shared") != "shared":
            raise ValueError("UBTree requires a shared hidden projection")
        if metadata.get("token_factorizer") != "target_embedding_mlp":
            raise ValueError("UBTree requires deep target-embedding codebooks")
        if metadata.get("depth_conditioning") != "unary_correction_two_scale":
            raise ValueError("UBTree requires learned depth calibration")
        self.bigram_selector = DFlashHiddenBigramSelector(config)
        self.bigram_selector.reset_parameters(config.initializer_range)

    def train(self, mode=True):
        if mode:
            self._ubtree_graph = None
        return super().train(mode)

    def _apply(self, fn, recurse=True):
        self._ubtree_graph = None
        return super()._apply(fn, recurse=recurse)

    @torch.inference_mode()
    def spec_generate(
        self,
        target,
        input_ids,
        max_new_tokens,
        stop_token_ids,
        temperature,
        *,
        use_cuda_graph=True,
        return_stats=False,
    ):
        from specforge.inference.ubtree.generate import generate

        result = generate(
            self,
            target,
            input_ids,
            max_new_tokens=max_new_tokens,
            stop_token_ids=stop_token_ids,
            temperature=temperature,
            use_cuda_graph=use_cuda_graph,
        )
        if return_stats:
            return result
        return result.output_ids, result.acceptance_lengths


# The academic release predates the native algorithm name. Both names refer to
# exactly the same state-dict layout, not separate implementations.
register_draft(UBTreeDraftModel, name="DFlashBigramSelectorDraftModel")
