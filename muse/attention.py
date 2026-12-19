"""FlashAttention-3 (``sgl_fa3``) attention backend for the HF Muse Glimmer decoder.

Registered as ``attn_implementation="muse_fa3"``. Handles causal prefill and append-only
continuation over an HF cache (queries are the last ``L`` key positions). Muse's local layers
pass ``sliding_window=2048``; HF semantics allow ``q - k < window`` which is FA's
``window_size=(window - 1, 0)``.
"""

from __future__ import annotations

import torch

BACKEND_NAME = "muse_fa3"
_registered = False


def _fa3_attention(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask,
    dropout: float = 0.0,
    scaling=None,
    sliding_window=None,
    **kwargs,
):
    from sgl_fa3 import flash_attn_varlen_func

    del attention_mask, dropout, kwargs
    batch, heads, q_len, head_dim = query.shape
    kv_heads, kv_len = key.shape[1], key.shape[2]
    q = query.transpose(1, 2).reshape(batch * q_len, heads, head_dim)
    k = key.transpose(1, 2).reshape(batch * kv_len, kv_heads, head_dim)
    v = value.transpose(1, 2).reshape(batch * kv_len, kv_heads, value.shape[-1])
    device = query.device
    cu_q = torch.arange(0, (batch + 1) * q_len, q_len, device=device, dtype=torch.int32)
    cu_k = torch.arange(0, (batch + 1) * kv_len, kv_len, device=device, dtype=torch.int32)
    window = (int(sliding_window) - 1, 0) if sliding_window else (-1, -1)
    out = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_seqlen_q=q_len,
        max_seqlen_k=kv_len,
        softmax_scale=scaling,
        causal=True,
        window_size=window,
    )
    if isinstance(out, tuple):
        out = out[0]
    return out.reshape(batch, q_len, heads, -1), None


def register_muse_fa3() -> str:
    global _registered
    if not _registered:
        from transformers import AttentionInterface, AttentionMaskInterface
        from transformers.masking_utils import flash_attention_mask

        AttentionInterface.register(BACKEND_NAME, _fa3_attention)
        AttentionMaskInterface.register(BACKEND_NAME, flash_attention_mask)
        _registered = True
    return BACKEND_NAME
