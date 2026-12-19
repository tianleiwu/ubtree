"""Static-KV-cache Muse Glimmer target for batched prefill and tree verification.

Exact model semantics are preserved during verification: a tree node at depth ``d`` sits at logical
position ``P + d`` (``P`` = committed length) and sees (a) committed tokens within the 2048-token window
anchored at its own logical position on sliding layers (all committed tokens on global NoPE layers) and
(b) its ancestors in the tree, itself included. Every layer runs FA3 over the committed keys all nodes
share and one fused Triton kernel for the depth-dependent window boundary and the tree, merged through
their log-sum-exp (see ``muse.harness.kernels``). All verification inputs are device tensors with static
shapes, so a step can be captured in a CUDA graph per (batch, nodes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F


@dataclass
class VerifyOutput:
    final_hidden: torch.Tensor  # [B, N, H] (final norm applied)
    aux: torch.Tensor  # [B, N, len(capture) * H]
    extra: tuple = ()


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """``x`` [..., T, heads, D]; ``cos``/``sin`` [..., T, D]."""

    cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


class GraphCache:
    """Lazily captures ``fn`` per input-shape key; replays with inputs copied into static buffers."""

    def __init__(self, fn: Callable, enabled: bool = True) -> None:
        self.fn = fn
        self.enabled = enabled
        self.graphs: dict = {}
        self.pool = None

    def __call__(self, *inputs):
        if not self.enabled:
            return self.fn(*inputs)
        key = tuple((tuple(t.shape), t.dtype) for t in inputs)
        entry = self.graphs.get(key)
        if entry is None:
            static = [t.clone() for t in inputs]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.fn(*static)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            if self.pool is None:
                self.pool = torch.cuda.graph_pool_handle()
            with torch.cuda.graph(graph, pool=self.pool):
                outputs = self.fn(*static)
            entry = (graph, static, outputs)
            self.graphs[key] = entry
        graph, static, outputs = entry
        for dst, src in zip(static, inputs):
            dst.copy_(src, non_blocking=True)
        graph.replay()
        return outputs


class TargetEngine:
    def __init__(
        self,
        target,
        *,
        max_batch: int,
        max_len: int,
        capture_layers: Sequence[int],
        prefill_chunk: int = 8192,
        max_depth: int = 15,
        use_graphs: bool = True,
    ) -> None:
        config = target.config
        self.target = target
        self.model = target.model
        self.layers = list(target.model.layers)
        self.num_layers = len(self.layers)
        self.local = [t == "sliding_attention" for t in config.layer_types]
        self.rope = [bool(theta) for theta in config.layer_rope_theta]
        self.window = int(config.sliding_window)
        self.boundary = max(16, 1 << int(max_depth).bit_length())  # tree node depths must stay <= max_depth
        self.heads = int(config.num_attention_heads)
        self.kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.group = self.heads // self.kv_heads
        self.scale = self.head_dim**-0.5
        self.capture = list(capture_layers)
        self.capture_set = set(self.capture)
        self.prefill_chunk = int(prefill_chunk)
        self.max_batch = int(max_batch)
        self.max_len = int(max_len)
        device = target.device
        shape = (self.num_layers, self.max_batch, self.max_len, self.kv_heads, self.head_dim)
        self.k_cache = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        self.v_cache = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        self.lengths = [0] * self.max_batch
        self.device = device
        self.post: Optional[Callable] = None  # optional logits post-processing captured with verify
        self._fuse_weights(config)
        self._graphed = GraphCache(self._verify_core, enabled=use_graphs)

    @torch.no_grad()
    def _fuse_weights(self, config) -> None:
        """One GEMM for q/k/v/gate and one for MLP gate/up; module weights become views (no copies)."""

        self.qkvg_split = (
            self.heads * self.head_dim,
            self.kv_heads * self.head_dim,
            self.kv_heads * self.head_dim,
            self.heads * self.head_dim,
        )
        self.eps = float(config.rms_norm_eps)
        self.post_eps = float(config.post_norm_eps)
        cached = getattr(self.target, "_muse_fused_weights", None)
        if cached is not None:
            self.fused = cached
        else:
            self.fused = []
            for layer in self.layers:
                attn, mlp = layer.self_attn, layer.mlp
                projections = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj)
                qkvg = torch.cat([m.weight.data for m in projections], dim=0)
                offset = 0
                for module, rows in zip(projections, self.qkvg_split):
                    module.weight.data = qkvg[offset : offset + rows]
                    offset += rows
                gate_up = torch.cat([mlp.gate_proj.weight.data, mlp.up_proj.weight.data], dim=0)
                inner = mlp.gate_proj.weight.shape[0]
                mlp.gate_proj.weight.data = gate_up[:inner]
                mlp.up_proj.weight.data = gate_up[inner:]
                self.fused.append((qkvg, gate_up))
            self.target._muse_fused_weights = self.fused
        torch.cuda.empty_cache()
        self.ones_head = torch.ones(self.head_dim, dtype=torch.bfloat16, device=self.device)
        self.ones_hidden = torch.ones(int(config.hidden_size), dtype=torch.bfloat16, device=self.device)

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        from sgl_kernel import rmsnorm

        rows = F.embedding(ids, self.model.embed_tokens.weight)
        shape = rows.shape
        return rmsnorm(rows.reshape(-1, shape[-1]), self.ones_hidden, self.eps).view(shape)

    def _forward_layers(self, x: torch.Tensor, cos, sin, attention: Callable):
        """Decoder stack with fused norms. ``attention(li, q, k, v)`` returns [..., heads, D]."""

        from sgl_kernel import gemma_fused_add_rmsnorm, gemma_rmsnorm, rmsnorm, silu_and_mul

        shape = x.shape
        hidden_size = shape[-1]
        residual = x.reshape(-1, hidden_size).contiguous()
        h = gemma_rmsnorm(residual, self.layers[0].input_layernorm.weight, self.eps)
        captured = {}
        for li, layer in enumerate(self.layers):
            attn = layer.self_attn
            qkvg, gate_up = self.fused[li]
            q, k, v, gate = F.linear(h, qkvg).split(self.qkvg_split, dim=-1)
            tokens = h.shape[0]
            q = rmsnorm(q.reshape(-1, self.head_dim), self.ones_head, self.eps).view(tokens, self.heads, self.head_dim)
            q = q * attn.qk_scale_factor
            k = rmsnorm(k.reshape(-1, self.head_dim), self.ones_head, self.eps).view(tokens, self.kv_heads, self.head_dim)
            v = v.reshape(tokens, self.kv_heads, self.head_dim)
            q = q.view(*shape[:-1], self.heads, self.head_dim)
            k = k.view(*shape[:-1], self.kv_heads, self.head_dim)
            v = v.view(*shape[:-1], self.kv_heads, self.head_dim)
            if self.rope[li]:
                q, k = _rope(q, cos, sin), _rope(k, cos, sin)
            out = attention(li, q, k, v).reshape(tokens, -1) * torch.sigmoid(gate)
            out = gemma_rmsnorm(attn.o_proj(out), layer.post_attention_layernorm.weight, self.post_eps)
            gemma_fused_add_rmsnorm(out, residual, layer.pre_feedforward_layernorm.weight, self.eps)
            mlp_out = layer.mlp.down_proj(silu_and_mul(F.linear(out, gate_up)))
            mlp_out = gemma_rmsnorm(mlp_out, layer.post_feedforward_layernorm.weight, self.post_eps)
            if li + 1 < self.num_layers:
                gemma_fused_add_rmsnorm(mlp_out, residual, self.layers[li + 1].input_layernorm.weight, self.eps)
                h = mlp_out
            else:
                residual += mlp_out
            if li in self.capture_set:
                captured[li] = residual.clone()
        final = rmsnorm(residual, self.model.norm.weight, self.eps).view(shape)
        aux = torch.cat([captured[i] for i in self.capture], dim=-1).view(*shape[:-1], -1)
        return final, aux

    def reset(self, slot: int) -> None:
        self.lengths[slot] = 0

    # -- prefill ---------------------------------------------------------------------------------------
    @torch.no_grad()
    def prefill(self, slot: int, input_ids: torch.Tensor):
        """Append ``input_ids`` [T] to ``slot``. Returns ``(last_final_hidden [H], aux [T, C*H])``."""

        from sgl_fa3 import flash_attn_varlen_func

        start = self.lengths[slot]
        total = start + int(input_ids.numel())
        if total > self.max_len:
            raise ValueError(f"sequence {total} exceeds max_len {self.max_len}")
        aux_chunks = []
        last_hidden = None
        for s0 in range(0, int(input_ids.numel()), self.prefill_chunk):
            ids = input_ids[s0 : s0 + self.prefill_chunk]
            p0 = start + s0
            p1 = p0 + int(ids.numel())
            x = self._embed(ids)
            positions = torch.arange(p0, p1, device=self.device)
            cos, sin = self.model.rotary_emb(x, positions[None])
            cos, sin = cos[0], sin[0]
            cu_q = torch.tensor([0, p1 - p0], dtype=torch.int32, device=self.device)

            def attention(li, q, k, v):
                self.k_cache[li, slot, p0:p1] = k
                self.v_cache[li, slot, p0:p1] = v
                lo = max(0, p0 - (self.window - 1)) if self.local[li] else 0
                cu_k = torch.tensor([0, p1 - lo], dtype=torch.int32, device=self.device)
                out = flash_attn_varlen_func(
                    q,
                    self.k_cache[li, slot, lo:p1],
                    self.v_cache[li, slot, lo:p1],
                    cu_q,
                    cu_k,
                    max_seqlen_q=p1 - p0,
                    max_seqlen_k=p1 - lo,
                    softmax_scale=self.scale,
                    causal=True,
                    window_size=(self.window - 1, 0) if self.local[li] else (-1, -1),
                )
                return out[0] if isinstance(out, tuple) else out

            final, aux = self._forward_layers(x, cos, sin, attention)
            aux_chunks.append(aux)
            last_hidden = final[-1]
        self.lengths[slot] = total
        return last_hidden, torch.cat(aux_chunks, dim=0)

    # -- tree verification -----------------------------------------------------------------------------
    @torch.no_grad()
    def verify(
        self,
        slots: Sequence[int],
        tokens: torch.Tensor,
        depths: torch.Tensor,
        ancestors: torch.Tensor,
        post_inputs: Sequence[torch.Tensor] = (),
    ) -> VerifyOutput:
        """Run ``N`` tree nodes per request. ``tokens``/``depths`` [B, N]; ``ancestors`` [B, N, N] (row i
        marks the nodes i may attend to, itself included). Node K/V are written at slots ``P..P+N-1`` and
        stay there until committed. ``post(final, aux, slots, starts, *post_inputs)`` runs inside the same
        graph (the decoder's walk + :meth:`commit_device`)."""

        nodes = tokens.shape[1]
        starts = [self.lengths[s] for s in slots]
        if max(starts) + nodes > self.max_len:
            raise ValueError("verify would exceed max_len")
        meta = torch.tensor([list(slots), starts], dtype=torch.int64, pin_memory=True).to(
            self.device, non_blocking=True
        )
        inputs = (tokens, depths, ancestors, meta, *post_inputs)
        outputs = self._graphed(*(t.contiguous() for t in inputs))
        return VerifyOutput(outputs[0], outputs[1], tuple(outputs[2:]))

    def _verify_core(self, tokens, depths, ancestors, meta, *post_inputs):
        from sgl_fa3 import flash_attn_with_kvcache

        from muse.harness.kernels import tree_attention

        batch, nodes = tokens.shape
        slots, starts = meta[0], meta[1]
        positions = starts[:, None] + depths
        x = self._embed(tokens)
        cos, sin = self.model.rotary_emb(x, positions)

        # Sliding layers: FA3 covers the committed keys every node sees, [P + boundary - W + 1, P); the
        # kernel adds the `boundary` oldest window keys (visible to depth d iff j >= d) and the tree.
        span = self.window - 1
        cache_seqlens = starts.to(torch.int32)
        leftpad = (starts - span + self.boundary).clamp(min=0).to(torch.int32)
        batch_index = slots.to(torch.int32)

        def attention(li, q, k, v):
            local = self.local[li]
            prefix_out, prefix_lse = flash_attn_with_kvcache(
                q,
                self.k_cache[li],
                self.v_cache[li],
                cache_seqlens=cache_seqlens,
                cache_batch_idx=batch_index,
                cache_leftpad=leftpad if local else None,
                softmax_scale=self.scale,
                causal=False,
                return_softmax_lse=True,
            )[:2]
            return tree_attention(
                q,
                k,
                v,
                self.k_cache[li],
                self.v_cache[li],
                starts,
                slots,
                scale=self.scale,
                prefix_out=prefix_out,
                prefix_lse=prefix_lse,
                depths=depths,
                ancestors=ancestors,
                boundary=self.boundary if local else 0,
                window_left=span,
                write_cache=True,
            )

        final, aux = self._forward_layers(x, cos, sin, attention)
        extra = self.post(final, aux, slots, starts, *post_inputs) if self.post is not None else ()
        return (final, aux, *extra)

    # -- commit ------------------------------------------------------------------------------------------
    def commit_device(self, slots, starts, path_nodes, path_valid) -> None:
        """Inside the verify graph: keep the accepted path (node indices ``path_nodes`` [B, M], root first,
        increasing) at positions ``P..P+M-1``. Padded entries copy a position onto itself; callers then
        :meth:`advance` the host-side lengths."""

        offsets = torch.arange(path_nodes.shape[1], device=path_nodes.device)
        dst = starts[:, None] + offsets
        src = torch.where(path_valid, starts[:, None] + path_nodes, dst)
        rows = slots[:, None].expand_as(dst)
        for cache in (self.k_cache, self.v_cache):
            cache[:, rows, dst] = cache[:, rows, src]

    def advance(self, slot: int, count: int) -> None:
        self.lengths[slot] += count

    def logits(self, final_hidden: torch.Tensor) -> torch.Tensor:
        return self.target.true_logits(final_hidden)
