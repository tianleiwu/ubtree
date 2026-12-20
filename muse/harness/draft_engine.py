"""Incremental DFlash-family draft (DFlash-2 backbone, optionally with the UBTree selector).

Context keys/values come from committed tokens' target features (``fc`` -> ``hidden_norm`` -> per-layer
``k_proj``/``v_proj``, RoPE at their positions) and are cached per request. Each step runs one block
(anchor + mask tokens) per request with the verified Muse serving contract: block query ``j`` sees
context positions in ``[anchor + j - 2047, anchor)`` and every token of its own block. The block forward
takes device tensors with static shapes and is captured in a CUDA graph per batch size.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch

from muse.harness.target_engine import GraphCache, _rope
from muse.replay import set_inference_block_size


class DraftEngine:
    def __init__(
        self,
        draft,
        target,
        *,
        max_batch: int,
        max_len: int,
        block: int,
        use_graphs: bool = True,
        block_causal: bool = False,
    ) -> None:
        config = draft.config
        self.draft = draft
        self.target = target
        self.layers = list(draft.layers)
        self.block = int(block)
        # Muse's DFlash-2 is served bidirectionally inside the block; Qwen4's causally.
        self.block_causal = bool(block_causal)
        if not draft.sliding_window:
            raise ValueError("DraftEngine expects a sliding-window draft (Muse DFlash-2 backbone)")
        self.window = int(draft.sliding_window)
        self.heads = int(config.num_attention_heads)
        self.kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
        self.group = self.heads // self.kv_heads
        self.scale = self.head_dim**-0.5
        self.mask_token_id = int(draft.mask_token_id)
        device = target.device
        self.device = device
        shape = (len(self.layers), max_batch, max_len, self.kv_heads, self.head_dim)
        self.k_cache = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        self.v_cache = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        self.lengths = [0] * max_batch
        self.post: Optional[Callable] = None  # optional proposal head captured with the block forward
        set_inference_block_size(draft, self.block)
        self._graphed = GraphCache(self._propose_core, enabled=use_graphs)

    def reset(self, slot: int) -> None:
        self.lengths[slot] = 0

    @torch.no_grad()
    def extend_context(self, slot: int, aux: torch.Tensor) -> None:
        """Append committed tokens' target features ``aux`` [n, C*H] at the next positions."""

        start = self.lengths[slot]
        count = int(aux.shape[0])
        positions = torch.arange(start, start + count, device=self.device)
        hidden = self.draft.hidden_norm(self.draft.fc(aux))
        cos, sin = self.draft.rotary_emb(hidden, positions[None])
        cos, sin = cos[0], sin[0]
        for li, layer in enumerate(self.layers):
            attn = layer.self_attn
            k = attn.k_norm(attn.k_proj(hidden).view(count, self.kv_heads, self.head_dim))
            v = attn.v_proj(hidden).view(count, self.kv_heads, self.head_dim)
            self.k_cache[li, slot, start : start + count] = _rope(k, cos, sin)
            self.v_cache[li, slot, start : start + count] = v
        self.lengths[slot] = start + count

    def extend_device(self, slots, starts, aux, path_nodes) -> None:
        """Inside the verify graph: append the accepted path's target features (rows ``path_nodes`` [B, M]
        of ``aux`` [B, N, C*H]) at positions ``P..P+M-1``. Rows past a path's end land beyond the committed
        context, where the next extend overwrites them before any read; callers :meth:`advance` lengths."""

        batch, count = path_nodes.shape
        rows = aux.gather(1, path_nodes[..., None].expand(-1, -1, aux.shape[-1]))
        positions = starts[:, None] + torch.arange(count, device=aux.device)
        hidden = self.draft.hidden_norm(self.draft.fc(rows))
        cos, sin = self.draft.rotary_emb(hidden, positions)
        slot_col = slots[:, None]
        for li, layer in enumerate(self.layers):
            attn = layer.self_attn
            k = attn.k_norm(attn.k_proj(hidden).view(batch, count, self.kv_heads, self.head_dim))
            v = attn.v_proj(hidden).view(batch, count, self.kv_heads, self.head_dim)
            self.k_cache[li][slot_col, positions] = _rope(k, cos, sin)
            self.v_cache[li][slot_col, positions] = v

    def advance(self, slot: int, count: int) -> None:
        self.lengths[slot] += count

    @torch.no_grad()
    def propose(self, slots: Sequence[int], anchor_tokens: torch.Tensor):
        """Returns ``(hidden [B, block-1, H], *post outputs)``. The anchor of request ``b`` sits at position
        ``lengths[slot]`` (all earlier tokens are committed context)."""

        set_inference_block_size(self.draft, self.block)
        anchors = [self.lengths[s] for s in slots]
        meta = torch.tensor([list(slots), anchors], dtype=torch.int64, pin_memory=True).to(
            self.device, non_blocking=True
        )
        return self._graphed(anchor_tokens.contiguous(), meta)

    def _propose_core(self, anchor_tokens, meta):
        from sgl_fa3 import flash_attn_with_kvcache

        from muse.harness.kernels import tree_attention

        slots, anchors = meta[0], meta[1]
        batch = anchor_tokens.shape[0]
        block = self.block
        device = anchor_tokens.device
        offsets = torch.arange(block, device=device)
        noise = torch.full((batch, block), self.mask_token_id, dtype=torch.long, device=device)
        noise[:, 0] = anchor_tokens
        x = self.target.raw_embed(noise)
        positions = anchors[:, None] + offsets
        cos, sin = self.draft.rotary_emb(x, positions)

        # FA3 covers context keys every block query sees; the kernel adds the `block` oldest window keys
        # (query j sees window key i iff i >= j) and the whole block.
        span = self.window - 1
        boundary = max(16, 1 << (block - 1).bit_length())
        depths = offsets.expand(batch, block).contiguous()
        ancestors = None
        if self.block_causal:
            ancestors = torch.ones((block, block), dtype=torch.bool, device=device).tril()
            ancestors = ancestors.expand(batch, -1, -1).contiguous()
        cache_seqlens = anchors.to(torch.int32)
        leftpad = (anchors - span + boundary).clamp(min=0).to(torch.int32)
        batch_index = slots.to(torch.int32)
        for li, layer in enumerate(self.layers):
            residual = x
            h = layer.input_layernorm(x)
            h, attention_kernel = layer.attention_conv.prepare(h)
            attn = layer.self_attn
            q = attn.q_norm(attn.q_proj(h).view(batch, block, self.heads, self.head_dim))
            k = attn.k_norm(attn.k_proj(h).view(batch, block, self.kv_heads, self.head_dim))
            v = attn.v_proj(h).view(batch, block, self.kv_heads, self.head_dim)
            q, k = _rope(q, cos, sin), _rope(k, cos, sin)
            prefix_out, prefix_lse = flash_attn_with_kvcache(
                q,
                self.k_cache[li],
                self.v_cache[li],
                cache_seqlens=cache_seqlens,
                cache_batch_idx=batch_index,
                cache_leftpad=leftpad,
                softmax_scale=self.scale,
                causal=False,
                return_softmax_lse=True,
            )[:2]
            out = tree_attention(
                q,
                k,
                v,
                self.k_cache[li],
                self.v_cache[li],
                anchors,
                slots,
                scale=self.scale,
                prefix_out=prefix_out,
                prefix_lse=prefix_lse,
                depths=depths,
                ancestors=ancestors,
                boundary=boundary,
                window_left=span,
            ).reshape(batch, block, self.heads * self.head_dim)
            h = attn.o_proj(out)
            h = layer.attention_conv.finish(h, attention_kernel)
            x = residual + h
            residual = x
            h = layer.post_attention_layernorm(x)
            h, mlp_kernel = layer.mlp_conv.prepare(h)
            h = layer.mlp(h)
            h = layer.mlp_conv.finish(h, mlp_kernel)
            x = residual + h
        hidden = self.draft.norm(x)[:, 1:].contiguous()
        extra = self.post(hidden, anchor_tokens) if self.post is not None else ()
        return (hidden, *extra)
