"""The target's sampling distribution as SGLang builds it for speculative verification."""

from __future__ import annotations

import torch


def sparse_target_probs(logits: torch.Tensor, temperature: float, top_k: int, top_p: float):
    """Temperature, then joint top-k / top-p filtering (SGLang ``build_speculative_verify_target_probs``):
    top-p keeps the smallest prefix of the top-k whose mass under the *full* distribution reaches
    ``top_p``. Returns ``(ids, probs)`` [..., top_k] with zeros on filtered entries."""

    if temperature <= 0 or top_k <= 0:
        raise ValueError("sparse target probabilities need temperature > 0 and top_k > 0")
    scaled = logits.float() / temperature
    values, ids = scaled.topk(top_k, dim=-1)
    probs = torch.softmax(values, dim=-1)
    if top_p < 1.0:
        topk_mass = torch.exp(torch.logsumexp(values, dim=-1) - torch.logsumexp(scaled, dim=-1))
        threshold = (top_p / topk_mass).clamp(max=1.0)
        cumulative = probs.cumsum(dim=-1)
        probs = probs.masked_fill(cumulative - probs > threshold[..., None], 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True)
    return ids, probs
