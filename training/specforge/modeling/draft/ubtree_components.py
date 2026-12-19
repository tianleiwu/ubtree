"""UBTree deep token codebooks and learned depth calibration.

Adapted from flashflow-ubtree's academic reference implementation. Parameter
names are retained so published CP/S1/S3 checkpoints load without conversion.
"""

from __future__ import annotations

from typing import Literal, Optional

import torch
from torch import nn
from torch.nn import functional as F

TokenFactorRole = Literal["predecessor", "successor"]


class _TokenFactorMLP(nn.Module):
    def __init__(self, embedding_size: int, hidden_size: int, rank: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(
            int(embedding_size), int(hidden_size), bias=False
        )
        self.output_projection = nn.Linear(int(hidden_size), int(rank), bias=False)

    def forward(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        return self.output_projection(F.silu(self.input_projection(token_embeddings)))

    def reset_parameters(self, initializer_range: float) -> None:
        nn.init.normal_(
            self.input_projection.weight,
            mean=0.0,
            std=float(initializer_range),
        )
        nn.init.normal_(
            self.output_projection.weight,
            mean=0.0,
            std=float(initializer_range),
        )


class TargetEmbeddingTokenFactorizer(nn.Module):
    """S1 token factors derived from a frozen target embedding.

    The target embedding is an input, not an owned parameter.  This avoids copying a
    Qwen-sized embedding into every selector checkpoint.  Training gathers only rows
    used by the sampled predecessor/candidate lattice.  Inference calls
    :meth:`materialize_cache` once and subsequently performs the same small table
    gathers as the historical selector.
    """

    def __init__(
        self,
        *,
        embedding_size: int,
        hidden_size: int,
        rank: int,
        vocab_size: int,
    ) -> None:
        super().__init__()
        if min(embedding_size, hidden_size, rank, vocab_size) <= 0:
            raise ValueError("S1 factorizer dimensions must be positive.")
        self.embedding_size = int(embedding_size)
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.vocab_size = int(vocab_size)
        self.predecessor_mlp = _TokenFactorMLP(
            self.embedding_size, self.hidden_size, self.rank
        )
        self.successor_mlp = _TokenFactorMLP(
            self.embedding_size, self.hidden_size, self.rank
        )
        self.register_buffer("_predecessor_cache", torch.empty(0), persistent=False)
        self.register_buffer("_successor_cache", torch.empty(0), persistent=False)
        self._cache_signature: Optional[tuple] = None

    def reset_parameters(self, initializer_range: float) -> None:
        self.predecessor_mlp.reset_parameters(initializer_range)
        self.successor_mlp.reset_parameters(initializer_range)
        self.clear_cache()

    def clear_cache(self) -> None:
        device = self._predecessor_cache.device
        self._predecessor_cache = torch.empty(0, device=device)
        self._successor_cache = torch.empty(0, device=device)
        self._cache_signature = None

    def _apply(self, fn, recurse=True):
        # ``_predecessor_cache`` / ``_successor_cache`` are persistent=False runtime
        # caches, rebuilt lazily by ``materialize_cache``. ``from_pretrained``
        # meta-initializes them (they are absent from the checkpoint), which makes a
        # subsequent ``module.to(device)`` raise "Cannot copy out of meta tensor".
        # Drop the meta placeholders to real empty tensors first so the device/dtype
        # move is a no-op copy; the next forward rebuilds the cache on-device.
        if self._predecessor_cache.is_meta or self._successor_cache.is_meta:
            self._predecessor_cache = torch.empty(0)
            self._successor_cache = torch.empty(0)
            self._cache_signature = None
        return super()._apply(fn, recurse)

    def _validate_embedding(self, embedding_weight: torch.Tensor) -> None:
        expected = (self.vocab_size, self.embedding_size)
        if tuple(embedding_weight.shape) != expected:
            raise ValueError(
                "S1 target embedding shape mismatch: "
                f"expected {expected}, got {tuple(embedding_weight.shape)}."
            )

    def _mlp(self, role: TokenFactorRole) -> _TokenFactorMLP:
        if role == "predecessor":
            return self.predecessor_mlp
        if role == "successor":
            return self.successor_mlp
        raise ValueError(f"Unsupported token factor role: {role!r}.")

    def factors(
        self,
        token_ids: torch.LongTensor,
        *,
        role: TokenFactorRole,
        embedding_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return token factors from live embeddings (training) or cache (inference)."""

        if embedding_weight is not None:
            self._validate_embedding(embedding_weight)
            token_embeddings = F.embedding(token_ids, embedding_weight)
            mlp = self._mlp(role)
            token_embeddings = token_embeddings.to(
                dtype=mlp.input_projection.weight.dtype
            )
            return mlp(token_embeddings)

        cache = (
            self._predecessor_cache if role == "predecessor" else self._successor_cache
        )
        if cache.numel() == 0:
            raise RuntimeError(
                "S1 inference token factors are not materialized. Pass the frozen "
                "target embedding during training or call materialize_cache first."
            )
        return F.embedding(token_ids, cache)

    def _signature(self, embedding_weight: torch.Tensor) -> tuple:
        parameters = tuple(
            (int(parameter.data_ptr()), int(parameter._version))
            for parameter in self.parameters()
        )
        return (
            int(embedding_weight.data_ptr()),
            int(embedding_weight._version),
            str(embedding_weight.device),
            str(embedding_weight.dtype),
            parameters,
        )

    def full_tables(self, embedding_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predecessor/successor factors for the whole vocabulary (differentiable; training)."""

        return self.predecessor_mlp(embedding_weight), self.successor_mlp(embedding_weight)

    @torch.inference_mode()
    def materialize_cache(
        self,
        embedding_weight: torch.Tensor,
        *,
        chunk_size: int = 4096,
    ) -> None:
        """Materialize both full-vocabulary factor tables once per loaded weights."""

        self._validate_embedding(embedding_weight)
        if int(chunk_size) <= 0:
            raise ValueError("S1 materialization chunk_size must be positive.")
        signature = self._signature(embedding_weight)
        if (
            self._cache_signature == signature
            and tuple(self._predecessor_cache.shape) == (self.vocab_size, self.rank)
            and tuple(self._successor_cache.shape) == (self.vocab_size, self.rank)
        ):
            return

        predecessor_chunks = []
        successor_chunks = []
        for start in range(0, self.vocab_size, int(chunk_size)):
            stop = min(start + int(chunk_size), self.vocab_size)
            rows = embedding_weight[start:stop]
            rows = rows.to(dtype=self.predecessor_mlp.input_projection.weight.dtype)
            predecessor_chunks.append(self.predecessor_mlp(rows))
            successor_chunks.append(self.successor_mlp(rows))
        self._predecessor_cache = torch.cat(predecessor_chunks, dim=0).contiguous()
        self._successor_cache = torch.cat(successor_chunks, dim=0).contiguous()
        self._cache_signature = signature

    @property
    def cache_ready(self) -> bool:
        return tuple(self._predecessor_cache.shape) == (
            self.vocab_size,
            self.rank,
        ) and tuple(self._successor_cache.shape) == (self.vocab_size, self.rank)


class CodebookResidualTokenFactorizer(TargetEmbeddingTokenFactorizer):
    """Free per-token codebooks plus UBTree's deep target-embedding factors as a residual.

    ``factor(t) = codebook[t] + MLP(E_target[t])``. The codebooks can be warm-started from a DFlash-2
    candidate selector (whose transition uses the same CP form with free codebooks); the residual MLPs
    start at zero (output projections zeroed), so such an initialization reproduces the DFlash-2 lattice
    exactly. Inference materializes the same two ``[vocab, rank]`` tables as the base factorizer.
    """

    def __init__(self, *, embedding_size: int, hidden_size: int, rank: int, vocab_size: int) -> None:
        super().__init__(
            embedding_size=embedding_size, hidden_size=hidden_size, rank=rank, vocab_size=vocab_size
        )
        self.predecessor_codebook = nn.Parameter(torch.zeros(self.vocab_size, self.rank))
        self.successor_codebook = nn.Parameter(torch.zeros(self.vocab_size, self.rank))

    def reset_parameters(self, initializer_range: float) -> None:
        super().reset_parameters(initializer_range)
        nn.init.zeros_(self.predecessor_mlp.output_projection.weight)
        nn.init.zeros_(self.successor_mlp.output_projection.weight)
        nn.init.normal_(self.predecessor_codebook, std=float(initializer_range))
        nn.init.zeros_(self.successor_codebook)

    def _codebook(self, role: TokenFactorRole) -> torch.Tensor:
        if role == "predecessor":
            return self.predecessor_codebook
        if role == "successor":
            return self.successor_codebook
        raise ValueError(f"Unsupported token factor role: {role!r}.")

    def factors(
        self,
        token_ids: torch.LongTensor,
        *,
        role: TokenFactorRole,
        embedding_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if embedding_weight is None:
            return super().factors(token_ids, role=role)
        residual = super().factors(token_ids, role=role, embedding_weight=embedding_weight)
        return F.embedding(token_ids, self._codebook(role)).to(residual.dtype) + residual

    def full_tables(self, embedding_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        predecessor, successor = super().full_tables(embedding_weight)
        return self.predecessor_codebook + predecessor, self.successor_codebook + successor

    @torch.inference_mode()
    def materialize_cache(self, embedding_weight: torch.Tensor, *, chunk_size: int = 4096) -> None:
        self._validate_embedding(embedding_weight)
        signature = self._signature(embedding_weight)
        if self._cache_signature == signature and self.cache_ready:
            return
        dtype = self.predecessor_mlp.input_projection.weight.dtype
        predecessor_chunks, successor_chunks = [], []
        for start in range(0, self.vocab_size, int(chunk_size)):
            stop = min(start + int(chunk_size), self.vocab_size)
            rows = embedding_weight[start:stop].to(dtype=dtype)
            predecessor_chunks.append(self.predecessor_codebook[start:stop].to(dtype) + self.predecessor_mlp(rows))
            successor_chunks.append(self.successor_codebook[start:stop].to(dtype) + self.successor_mlp(rows))
        self._predecessor_cache = torch.cat(predecessor_chunks, dim=0).contiguous()
        self._successor_cache = torch.cat(successor_chunks, dim=0).contiguous()
        self._cache_signature = signature


class DepthScoreConditioner(nn.Module):
    """S3 positive unary/correction scales for fixed block positions."""

    def __init__(self, num_positions: int) -> None:
        super().__init__()
        if int(num_positions) <= 0:
            raise ValueError("S3 num_positions must be positive.")
        self.num_positions = int(num_positions)
        self.unary_log_scale = nn.Parameter(torch.zeros(self.num_positions))
        self.correction_log_scale = nn.Parameter(torch.zeros(self.num_positions))

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.unary_log_scale)
        nn.init.zeros_(self.correction_log_scale)

    def scales(
        self, *, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.unary_log_scale.exp().to(device=device, dtype=dtype),
            self.correction_log_scale.exp().to(device=device, dtype=dtype),
        )

    @torch.no_grad()
    def scale_values(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.unary_log_scale.detach().float().exp(),
            self.correction_log_scale.detach().float().exp(),
        )
