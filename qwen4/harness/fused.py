"""Fused per-layer pieces of the Qwen4 verify step (``torch.compile``d once per shape, shared by all layers).

Weights are passed as tensors, so one compiled graph serves every layer of a kind; projections that read the same
input are concatenated into one GEMM (see :func:`fuse_layer_weights`). Numerics follow ``qwen4.model``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from qwen4.model import Rope, rms_norm_1p, rms_norm_gated


def _compile(fn):
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 256)
    return torch.compile(fn, dynamic=False, fullgraph=True)


def fuse_layer_weights(model) -> dict:
    """Concatenated projection weights per layer (the model's own tensors become views of them)."""

    cfg, w = model.cfg, model.w
    fused = {}

    def concat(names):
        tensors = [w[n] for n in names]
        out = torch.cat(tensors, dim=0)
        offset = 0
        for n, t in zip(names, tensors):
            w[n] = out[offset : offset + t.shape[0]]
            offset += t.shape[0]
        return out

    for layer in range(cfg.num_layers):
        p = f"layers.{layer}"
        entry = {}
        for stage in ("attn_hyper_connection", "mlp_hyper_connection"):
            entry[f"{stage}.down_inject"] = concat(
                [f"{p}.{stage}.input_mix_weight_down.weight", f"{p}.{stage}.block_inject_weight.weight"]
            )
        if cfg.layer_types[layer] == "linear_attention":
            entry["gdn_in"] = concat(
                [f"{p}.linear_attn.in_proj_qkv.weight", f"{p}.linear_attn.in_proj_z.weight",
                 f"{p}.linear_attn.in_proj_b.weight", f"{p}.linear_attn.in_proj_a.weight"]
            )
        else:
            entry["qsa_in"] = concat(
                [f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.k_proj.weight", f"{p}.self_attn.v_proj.weight",
                 f"{p}.self_attn.indexer.index_qk_proj.weight"]
            )
        entry["moe_in"] = concat(
            [f"{p}.mlp.gate.weight", f"{p}.mlp.shared_expert.gate_proj.weight", f"{p}.mlp.shared_expert.up_proj.weight",
             f"{p}.mlp.shared_expert_gate.weight"]
        )
        fused[layer] = entry
    torch.cuda.empty_cache()
    return fused


@_compile
def hc_read(x, norm_w, down_inject_w, up_w, hc: int, hidden: int, lowrank: int, eps: float):
    normed = rms_norm_1p(x, norm_w, eps, group=hidden)
    both = F.linear(normed, down_inject_w)
    mix = torch.sigmoid(F.linear(F.silu(both[..., :lowrank] / hc), up_w))
    mixed = (mix.unflatten(-1, (hc, hidden)) * normed.unflatten(-1, (hc, hidden))).mean(dim=-2)
    inject = 2 * torch.sigmoid(both[..., lowrank:] / hc)
    return mixed, inject


@_compile
def hc_inject(x, out, inject):
    return x + (out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)


@_compile
def hc_inject_read(x, out, inject, norm_w, down_inject_w, up_w, hc: int, hidden: int, lowrank: int, eps: float):
    """``hc_inject`` followed by the next stage's ``hc_read`` (one pass over the streams)."""

    x = x + (out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
    normed = rms_norm_1p(x, norm_w, eps, group=hidden)
    both = F.linear(normed, down_inject_w)
    mix = torch.sigmoid(F.linear(F.silu(both[..., :lowrank] / hc), up_w))
    mixed = (mix.unflatten(-1, (hc, hidden)) * normed.unflatten(-1, (hc, hidden))).mean(dim=-2)
    return x, mixed, 2 * torch.sigmoid(both[..., lowrank:] / hc)


@_compile
def gdn_in(x, w, key_dim: int, value_dim: int, heads_v: int):
    """One GEMM for qkv / z / b / a."""

    proj = F.linear(x, w)
    conv_dim = 2 * key_dim + value_dim
    qkv = proj[..., :conv_dim]
    z = proj[..., conv_dim : conv_dim + value_dim]
    b = proj[..., conv_dim + value_dim : conv_dim + value_dim + heads_v]
    a = proj[..., conv_dim + value_dim + heads_v :]
    return qkv, z, b, a


@_compile
def tree_conv(rows, conv_w):
    """``silu(sum_k w[:, k] * rows[..., k, :])`` with rows ordered oldest first (FP32 accumulate)."""

    return F.silu((rows.float() * conv_w.t().float()).sum(-2)).to(rows.dtype)


@_compile
def tree_conv_gather(history, nodes_rows, index, conv_w):
    """Tree conv reading ``cat(history, nodes_rows)`` [B, H + N, C] at ``index`` [B, N, K] (oldest tap first)."""

    source = torch.cat([history, nodes_rows], dim=1)
    batch, nodes, taps = index.shape
    rows = source.gather(1, index.reshape(batch, nodes * taps, 1).expand(-1, -1, source.shape[-1]))
    rows = rows.view(batch, nodes, taps, -1)
    return F.silu((rows.float() * conv_w.t().float()).sum(-2)).to(nodes_rows.dtype)


@_compile
def gdn_out(core, z, norm_w, out_w, eps: float, head_v: int):
    shape = core.shape
    out = rms_norm_gated(core.reshape(-1, head_v), z.reshape(-1, head_v), norm_w, eps).reshape(*shape[:-2], -1)
    return F.linear(out, out_w)


@_compile
def qsa_in(x, w, q_norm, k_norm, iq_norm, cos, sin, heads: int, kv_heads: int, head_dim: int, idx_heads: int,
           idx_dim: int, eps: float):
    proj = F.linear(x, w)
    q_size = heads * 2 * head_dim
    kv_size = kv_heads * head_dim
    q_gate = proj[..., :q_size].unflatten(-1, (heads, 2 * head_dim))
    q, gate = q_gate[..., :head_dim], q_gate[..., head_dim:]
    k = proj[..., q_size : q_size + kv_size].unflatten(-1, (kv_heads, head_dim))
    v = proj[..., q_size + kv_size : q_size + 2 * kv_size].unflatten(-1, (kv_heads, head_dim))
    idx = proj[..., q_size + 2 * kv_size :]
    iq = idx[..., : idx_heads * idx_dim].unflatten(-1, (idx_heads, idx_dim))
    raw = idx[..., idx_heads * idx_dim :]
    q = Rope.apply(rms_norm_1p(q, q_norm, eps), cos, sin)
    k = Rope.apply(rms_norm_1p(k, k_norm, eps), cos, sin)
    iq = Rope.apply(rms_norm_1p(iq, iq_norm, eps), cos, sin)
    return q.contiguous(), k.contiguous(), v.contiguous(), gate.reshape(*x.shape[:-1], -1), iq, raw


@_compile
def qsa_out(attn, gate, o_w):
    return F.linear(attn.reshape(gate.shape) * torch.sigmoid(gate), o_w)


@_compile
def moe_route(x, moe_in_w, experts: int, top_k: int, shared: int, norm_topk: bool):
    proj = F.linear(x, moe_in_w)
    logits = proj[..., :experts]
    probs = torch.softmax(logits, dim=-1, dtype=torch.float)
    weights, chosen = torch.topk(probs, top_k, dim=-1)
    if norm_topk:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    gate = proj[..., experts : experts + shared]
    up = proj[..., experts + shared : experts + 2 * shared]
    shared_gate = proj[..., experts + 2 * shared :]
    return weights.to(x.dtype), chosen, F.silu(gate) * up, shared_gate


@_compile
def moe_finish(routed, shared_act, shared_gate, sd_w):
    return routed + torch.sigmoid(shared_gate) * F.linear(shared_act, sd_w)


def experts_grouped(x, weights, chosen, w13, w2, num_experts: int):
    return _experts_grouped(x, weights, chosen, w13, w2, num_experts)


@_compile
def _experts_grouped(x, weights, chosen, w13, w2, num_experts: int):
    top_k = chosen.shape[-1]
    sorted_experts, perm = torch.sort(chosen.reshape(-1))
    rows = perm // top_k
    # Static-size counts (bincount has a data-dependent size, which graph capture cannot host-check).
    counts = torch.zeros(num_experts, dtype=torch.int32, device=x.device).scatter_add_(
        0, sorted_experts, torch.ones_like(sorted_experts, dtype=torch.int32)
    )
    offsets = torch.cumsum(counts, dim=0).to(torch.int32)
    hidden = torch._grouped_mm(x[rows], w13.transpose(-2, -1), offs=offsets)
    gate, up = hidden.chunk(2, dim=-1)
    hidden = torch._grouped_mm(F.silu(gate) * up, w2.transpose(-2, -1), offs=offsets)
    hidden = hidden.float() * weights.reshape(-1)[perm, None].float()
    out = torch.empty_like(hidden)
    out[perm] = hidden
    return out.view(-1, top_k, x.shape[-1]).sum(dim=1).to(x.dtype)


@_compile
def _act_mul(hidden):
    gate, up = hidden.chunk(2, dim=-1)
    return F.silu(gate) * up


@_compile
def _combine(hidden, weights, perm, top_k: int, width: int, dtype: torch.dtype):
    hidden = hidden.float() * weights[:, None].float()
    out = torch.empty_like(hidden)
    out[perm] = hidden
    return out.view(-1, top_k, width).sum(dim=1).to(dtype)


__all__ = [
    "experts_grouped",
    "fuse_layer_weights",
    "gdn_in",
    "gdn_out",
    "hc_inject",
    "hc_inject_read",
    "hc_read",
    "moe_finish",
    "moe_route",
    "qsa_in",
    "qsa_out",
    "tree_conv",
    "tree_conv_gather",
]
