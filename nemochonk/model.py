"""Text-only Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) target for drafter training and evaluation.

Same semantics as ``onnxruntime-genai/tools/python/nemochonk/pytorch_ref.py`` (BF16 projections, FP8-rounded
attention K/V and indexer, DSA top-2048 beyond 2048 keys), with kernels fast enough to colocate with training:

* Gated DeltaProduct: FLA's ``chunk_gated_delta_product`` (one decay per token before its 3 Householder steps)
  instead of the reference's per-token recurrence (sglang's chunk_gated_delta_rule over an interleaved 3T sequence
  is wrong when the gate cumsum repeats across sub-steps).
* Latent MoE: per-layer MXFP4 -> BF16 expert dequantization (exact) into a reusable buffer + grouped GEMMs.
* DSA: FA3 causal attention up to 2048 keys; beyond, an exact stable top-2048 indexer selection (earliest wins
  ties, as the reference) and the sparse GQA Triton kernel.

Taps are the normalized wide-residual readouts the ONNX graph already computes: ``taps[i]`` is the input of layer
``i``'s mixer (``rms(sum_s sigmoid(read_s) * stream_s) * w``), ``FINAL`` the readout that feeds the LM head.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open

DEFAULT_TARGET_PATH = "/data/models/NemoChonk-Nano-95B-A7B-Preview"
NUM_LAYERS = 72
FINAL = NUM_LAYERS  # tap id of the final readout
HIDDEN = 3072
VOCAB = 262144
GDP_HEADS, GDP_KEY, GDP_VALUE, GDP_STEPS = 24, 128, 64, 3
ATTN_HEADS, ATTN_DIM = 16, 256
INDEX_HEADS, INDEX_DIM, INDEX_TOP = 4, 128, 2048
LATENT, EXPERT_WIDTH, NUM_EXPERTS, TOP_K, ROUTED_SCALE = 768, 4096, 512, 10, 3.16
RELU2_CLAMP = 16.0
RMS_EPS, INDEX_LN_EPS = 1e-5, 1e-6
MAX_FORGET = 0.1


# ---------------------------------------------------------------------------------------------------
# Numerics helpers (bit-compatible with the reference)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight.float()).to(torch.bfloat16)


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = INDEX_LN_EPS) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), weight.float(), bias.float(), eps).to(torch.bfloat16)


def relu2_clamped(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return torch.square(F.relu(RELU2_CLAMP * torch.tanh(xf / RELU2_CLAMP))).to(x.dtype)


def round_fp8_blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    """Round to E4M3 with one power-of-two scale per ``block`` trailing values (smallest s with amax/s <= 448)."""
    shape = x.shape
    xf = x.float().reshape(*shape[:-1], shape[-1] // block, block)
    bits = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).contiguous().view(torch.int32)
    scale = ((bits + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = (xf / safe).to(torch.float8_e4m3fn).float() * safe
    q = torch.where(scale > 0, q, torch.zeros_like(q))
    return q.reshape(shape).to(x.dtype)


# Fused (torch.compile) versions of the elementwise chains that dominate the eager forward.
_compile = torch.compile(dynamic=True, fullgraph=True)


@_compile
def _read_rms(streams: torch.Tensor, factors: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
    z = (streams * factors.view(1, -1, 1)).sum(1)
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + RMS_EPS) * norm.float()).to(torch.bfloat16)


@_compile
def _write_streams(streams: torch.Tensor, retain: torch.Tensor, write: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
    return streams * retain.view(1, -1, 1) + write.view(1, -1, 1) * update.float().unsqueeze(1)


@_compile
def _relu2(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return torch.square(F.relu(RELU2_CLAMP * torch.tanh(xf / RELU2_CLAMP))).to(x.dtype)


@_compile
def _gdp_gate(o: torch.Tensor, gate: torch.Tensor, o_norm: torch.Tensor) -> torch.Tensor:
    y = o.float() * F.silu(gate.float().view(o.shape))
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + RMS_EPS)
    return (y.flatten(-2) * o_norm.float()).to(torch.bfloat16)


@_compile
def _combine_latent(weights: torch.Tensor, products: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
    z = (weights.unsqueeze(-1) * products.float()).sum(1)
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + RMS_EPS) * norm.float()).to(torch.bfloat16)


_round_fp8_blocks = _compile(round_fp8_blocks)


def stable_topk_desc(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the ``k`` largest FP32 scores per row, ties broken by the smaller index (a stable descending
    sort's prefix), via one int64 top-k on (order-preserving signed score key, reversed position)."""
    scores = scores.float() + 0.0  # -0.0 -> +0.0: equal floats must map to equal keys
    bits = scores.view(torch.int32).to(torch.int64)
    # Signed order-preserving key in [-2^31, 2^31): non-negative floats keep their bits, negative ones flip.
    key = torch.where(bits >= 0, bits, ((~bits) & 0xFFFFFFFF) - (1 << 31))
    pos = torch.arange(scores.shape[-1], device=scores.device, dtype=torch.int64)
    return torch.topk((key << 32) | (0xFFFFFFFF - pos), k, dim=-1, sorted=True).indices


@triton.jit
def _e2m1(code):
    mag = code & 7
    e = mag >> 1
    m = (mag & 1).to(tl.float32)
    value = tl.where(e == 0, m * 0.5, (1.0 + 0.5 * m) * tl.exp2((e - 1).to(tl.float32)))
    return tl.where((code & 8) != 0, -value, value)


@triton.jit
def _mxfp4_to_bf16_kernel(p_ptr, s_ptr, o_ptr, R, KH, BR: tl.constexpr, BC: tl.constexpr):
    rows = (tl.program_id(0) * BR + tl.arange(0, BR)).to(tl.int64)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    mask = (rows < R)[:, None] & (cols < KH)[None, :]
    b = tl.load(p_ptr + rows[:, None] * KH + cols[None, :], mask=mask, other=0).to(tl.int32)
    s = tl.load(s_ptr + rows[:, None] * (KH // 16) + cols[None, :] // 16, mask=mask, other=127).to(tl.float32)
    scale = tl.exp2(s - 127.0)
    lo = _e2m1(b & 15) * scale
    hi = _e2m1(b >> 4) * scale
    out = tl.reshape(tl.join(lo, hi), (BR, 2 * BC))
    ocols = tl.program_id(1) * 2 * BC + tl.arange(0, 2 * BC)
    omask = (rows < R)[:, None] & (ocols < 2 * KH)[None, :]
    tl.store(o_ptr + rows[:, None] * (2 * KH) + ocols[None, :], out.to(tl.bfloat16), mask=omask)


def dequant_mxfp4(packed: torch.Tensor, scales: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """[..., N, K/2] E2M1 bytes (low nibble = even column) with [..., N, K/32] E8M0 scales -> [..., N, K] BF16."""
    kh = packed.shape[-1]
    rows = packed.numel() // kh
    if out is None:
        out = torch.empty(*packed.shape[:-1], 2 * kh, dtype=torch.bfloat16, device=packed.device)
    br, bc = 32, 128
    with torch.cuda.device(packed.device):
        _mxfp4_to_bf16_kernel[(triton.cdiv(rows, br), triton.cdiv(kh, bc))](
            packed, scales, out, rows, kh, BR=br, BC=bc, num_warps=4
        )
    return out


# ---------------------------------------------------------------------------------------------------


class _Shards:
    def __init__(self, model_dir: Path, device: torch.device):
        self.dir = Path(model_dir)
        self.map = json.loads((self.dir / "consolidated.safetensors.index.json").read_text())["weight_map"]
        self.device = device
        self.handles = {}

    def get(self, name: str) -> torch.Tensor:
        shard = self.map[name]
        handle = self.handles.get(shard)
        if handle is None:
            handle = self.handles[shard] = safe_open(str(self.dir / shard), framework="pt", device=str(self.device))
        return handle.get_tensor(name)


def block_layout(pattern: str) -> list[tuple[int, str, bool]]:
    """``[(checkpoint layer index, kind in 'M*-', has_moe)]`` in execution order (an 'E' joins its mixer)."""
    blocks, i = [], 0
    while i < len(pattern):
        kind = pattern[i]
        assert kind in "M*-", (i, kind)
        has_moe = i + 1 < len(pattern) and pattern[i + 1] == "E"
        blocks.append((i, kind, has_moe))
        i += 2 if has_moe else 1
    return blocks


class NemoChonkText:
    """Frozen text decoder; ``forward`` runs one sequence from position 0."""

    def __init__(self, model_dir: str = DEFAULT_TARGET_PATH, device="cuda", verbose: bool = False):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        self.device = torch.device(device)
        params = json.loads((Path(model_dir) / "params.json").read_text())
        self.pattern = params["hybrid_layer_pattern"]
        assert len(self.pattern) == params["n_layers"] == NUM_LAYERS
        assert params["residual"]["wide_residual"]["num_residuals"] == 3
        self.blocks = block_layout(self.pattern)
        ck = _Shards(Path(model_dir), self.device)
        self.embed_weight = ck.get("tok_embeddings.weight")
        self.lm_head_weight = ck.get("output.weight")
        self.norm = ck.get("norm.weight")
        self.readout = torch.sigmoid(ck.get("wide_residual_readout.read_logit").float())
        self.layers = {}
        for idx, kind, has_moe in self.blocks:
            self.layers[idx] = self._load_block(ck, idx, kind, has_moe)
            if verbose:
                print(f"\rloaded layer {idx:2d} ({kind}{'E' if has_moe else ''})", end="", flush=True)
        if verbose:
            print(f"\nNemoChonk target: {torch.cuda.memory_allocated(self.device) / 2**30:.1f} GiB")
        self._w1 = torch.empty(NUM_EXPERTS, EXPERT_WIDTH, LATENT, dtype=torch.bfloat16, device=self.device)
        self._w2 = torch.empty(NUM_EXPERTS, LATENT, EXPERT_WIDTH, dtype=torch.bfloat16, device=self.device)

    # -- loading -----------------------------------------------------------------------------------
    @staticmethod
    def _connection(ck: _Shards, prefix: str):
        read = torch.sigmoid(ck.get(f"{prefix}.reader.read_logit").float())
        retain = 1.0 - MAX_FORGET * torch.sigmoid(-ck.get(f"{prefix}.writer.discount.retention_logit").float())
        write = 2.0 * torch.sigmoid(ck.get(f"{prefix}.writer.write_logit").float())
        return read, retain, write

    def _load_block(self, ck: _Shards, idx: int, kind: str, has_moe: bool) -> dict:
        pre = f"layers.{idx}"
        g = lambda n: ck.get(f"{pre}.{n}")  # noqa: E731
        L = {"kind": kind, "has_moe": has_moe}
        if kind in "M*":
            L["mixer_conn"] = self._connection(ck, f"{pre}.attention_connection")
            L["mixer_norm"] = g("attention_norm.weight")
        if kind == "M":
            a = "attention"
            # One fused projection: q 3072 | k 9216 | v 4608 | beta 72 | decay 24 | gate 1536.
            L["w_in"] = torch.cat([g(f"{a}.{n}.weight") for n in ("wq", "wk", "wv", "w_beta", "w_decay", "wo_gate")])
            L["wo"] = g(f"{a}.wo.weight")
            L["conv_w"] = torch.cat([g(f"{a}.{n}_conv1d.weight") for n in ("q", "k", "v")]).float().contiguous()
            L["a_log"] = g(f"{a}.decay.A_log").float()
            L["dt_bias"] = g(f"{a}.decay.dt_bias").float()
            L["o_norm"] = g(f"{a}.o_norm.weight")
        elif kind == "*":
            a = "attention"
            L["w_qkv"] = torch.cat([g(f"{a}.{n}.weight") for n in ("wq", "wk", "wv")])
            L["wo"] = g(f"{a}.wo.weight")
            L["idx_wq"] = g(f"{a}.indexer.wq_b.weight")
            L["idx_wk_w"] = torch.cat([g(f"{a}.indexer.wk.weight"), g(f"{a}.indexer.weights_proj.weight")])
            L["idx_q_ln"] = (g(f"{a}.indexer.q_input_norm.weight"), g(f"{a}.indexer.q_input_norm.bias"))
            L["idx_k_ln"] = (g(f"{a}.indexer.k_norm.weight"), g(f"{a}.indexer.k_norm.bias"))
        if kind == "-" or has_moe:
            L["ffn_conn"] = self._connection(ck, f"{pre}.ffn_connection")
            L["ffn_norm"] = g("ffn_norm.weight")
        if kind == "-":
            L["w1"], L["w2"] = g("ffn.ffn.w1.weight"), g("ffn.ffn.w2.weight")
        if has_moe:
            L["shortcut_read"] = torch.sigmoid(g("shortcut_moe_reader.read_logit").float())
            L["shortcut_norm"] = g("shortcut_moe_pre_norm.weight")
            L["gate"] = g("gate.weight").float()
            L["router_bias"] = g("router_biases").float()
            L["compress"] = g("routed_expert_down_proj.weight")
            L["latent_norm"] = g("routed_expert_norm.weight")
            L["expand"] = g("routed_expert_up_proj.weight")
            L["sw1"], L["sw2"] = g("shared_experts.w1.weight"), g("shared_experts.w2.weight")
            for n, shape in (("w1", (EXPERT_WIDTH, LATENT)), ("w2", (LATENT, EXPERT_WIDTH))):
                packed = torch.empty(NUM_EXPERTS, shape[0], shape[1] // 2, dtype=torch.uint8, device=self.device)
                scales = torch.empty(NUM_EXPERTS, shape[0], shape[1] // 32, dtype=torch.uint8, device=self.device)
                for e in range(NUM_EXPERTS):
                    packed[e].copy_(g(f"experts.{e}.{n}.weight"))
                    scales[e].copy_(g(f"experts.{e}.{n}.weight_scale"))
                L[f"e_{n}"], L[f"e_{n}_scale"] = packed, scales
        return L

    # -- residual streams --------------------------------------------------------------------------
    @staticmethod
    def read(streams: torch.Tensor, factors: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
        return _read_rms(streams, factors, norm)

    @staticmethod
    def write(streams: torch.Tensor, conn, update: torch.Tensor) -> torch.Tensor:
        _, retain, write = conn
        return _write_streams(streams, retain, write, update)

    # -- Gated DeltaProduct --------------------------------------------------------------------------
    def gdp(self, L: dict, x: torch.Tensor) -> torch.Tensor:
        with torch.cuda.device(x.device):
            return self._gdp(L, x)

    def _gdp(self, L: dict, x: torch.Tensor) -> torch.Tensor:
        from fla.modules.causal_conv1d import causal_conv1d
        from fla.ops.gated_delta_product import chunk_gated_delta_product

        T, H, S = x.shape[0], GDP_HEADS, GDP_STEPS
        qd, kd, vd = H * GDP_KEY, S * H * GDP_KEY, S * H * GDP_VALUE
        proj = F.linear(x, L["w_in"])
        qkv, beta, decay, gate = proj.split([qd + kd + vd, S * H, H, H * GDP_VALUE], dim=-1)
        conv, _ = causal_conv1d(qkv.unsqueeze(0).contiguous(), L["conv_w"], activation="silu")
        q, k, v = conv[0].split([qd, kd, vd], dim=-1)
        # Token-major Householder steps ([T, H, S, D] -> [T * S, H, D]), one decay per token before its S steps.
        k = k.reshape(T, H, S, GDP_KEY).transpose(1, 2).reshape(1, S * T, H, GDP_KEY)
        v = v.reshape(T, H, S, GDP_VALUE).transpose(1, 2).reshape(1, S * T, H, GDP_VALUE)
        b = torch.sigmoid(beta.float().view(T, H, S)).transpose(1, 2).reshape(1, S * T, H).to(torch.bfloat16)
        g = -torch.exp(L["a_log"]) * F.softplus(decay.float() + L["dt_bias"])
        o, _ = chunk_gated_delta_product(
            q=q.reshape(1, T, H, GDP_KEY),
            k=k.contiguous(),
            v=v.contiguous(),
            g=g.unsqueeze(0),
            beta=b.contiguous(),
            num_householder=S,
            scale=GDP_KEY**-0.5,
            use_qk_l2norm_in_kernel=True,
        )
        return F.linear(_gdp_gate(o[0], gate, L["o_norm"]), L["wo"])

    # -- DSA attention -------------------------------------------------------------------------------
    def dsa_indices(self, L: dict, x: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        """``[T, 2048]`` int32 key positions per query (valid first, -1 padded): causal below 2048 keys, the
        indexer's top-2048 (``sum_h w_h relu(q_h . k)``, earliest wins ties) beyond."""
        T = x.shape[0]
        kw = F.linear(x, L["idx_wk_w"])
        idx_k = round_fp8_blocks(layer_norm(kw[:, :INDEX_DIM], *L["idx_k_ln"]), INDEX_DIM).float()
        w = kw[:, INDEX_DIM:].float()
        idx_q = F.linear(layer_norm(x, *L["idx_q_ln"]), L["idx_wq"]).view(T, INDEX_HEADS, INDEX_DIM)
        idx_q = round_fp8_blocks(idx_q, INDEX_DIM).float()
        out = torch.full((T, INDEX_TOP), -1, dtype=torch.int32, device=x.device)
        dense = torch.arange(INDEX_TOP, device=x.device, dtype=torch.int32)
        out[:INDEX_TOP] = torch.where(dense[None, :] <= dense[:INDEX_TOP, None], dense[None, :], -1)
        positions = torch.arange(T, device=x.device)
        for start in range(INDEX_TOP, T, chunk):
            end = min(T, start + chunk)
            dots = torch.einsum("thd,pd->thp", idx_q[start:end], idx_k[:end])
            scores = (dots.clamp_min(0) * w[start:end, :, None]).sum(1)
            scores.masked_fill_(positions[None, :end] > positions[start:end, None], float("-inf"))
            out[start:end] = stable_topk_desc(scores, INDEX_TOP).to(torch.int32)
        return out

    def attention(self, L: dict, x: torch.Tensor) -> torch.Tensor:
        with torch.cuda.device(x.device):
            return self._attention(L, x)

    def _attention(self, L: dict, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[0]
        qkv = F.linear(x, L["w_qkv"])
        q, k, v = qkv.split([ATTN_HEADS * ATTN_DIM, ATTN_DIM, ATTN_DIM], dim=-1)
        q = q.reshape(T, ATTN_HEADS, ATTN_DIM)
        k = _round_fp8_blocks(k, 128).reshape(T, 1, ATTN_DIM)
        v = _round_fp8_blocks(v, 128).reshape(T, 1, ATTN_DIM)
        cu = torch.tensor([0, T], dtype=torch.int32, device=x.device)
        if T <= INDEX_TOP:
            from sgl_fa3 import flash_attn_varlen_func

            out = flash_attn_varlen_func(
                q, k, v, cu, cu, max_seqlen_q=T, max_seqlen_k=T, softmax_scale=1.0 / 16.0, causal=True
            )
            out = out[0] if isinstance(out, tuple) else out
        else:
            from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_fwd_interface_triton

            out = sparse_gqa_fwd_interface_triton(q, k, v, T, self.dsa_indices(L, x), cu, 1.0 / 16.0)
        return F.linear(out.reshape(T, -1), L["wo"])

    # -- MoE -----------------------------------------------------------------------------------------
    def routed_experts(self, L: dict, routed_in: torch.Tensor, dequantized: bool = False) -> torch.Tensor:
        T = routed_in.shape[0]
        p = torch.sigmoid(torch.matmul(routed_in.float(), L["gate"].t()))
        ids = stable_topk_desc(p + L["router_bias"], TOP_K)
        sel = p.gather(1, ids)
        weights = sel * (ROUTED_SCALE / sel.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny))
        latent = F.linear(routed_in, L["compress"])
        if not dequantized:
            dequant_mxfp4(L["e_w1"], L["e_w1_scale"], self._w1)
            dequant_mxfp4(L["e_w2"], L["e_w2_scale"], self._w2)
        flat = ids.reshape(-1)
        order = torch.argsort(flat, stable=True)
        rows = order // TOP_K
        offsets = torch.cumsum(torch.bincount(flat, minlength=NUM_EXPERTS), 0, dtype=torch.int32)
        h = torch._grouped_mm(latent[rows], self._w1.transpose(-2, -1), offs=offsets)
        h = torch._grouped_mm(_relu2(h), self._w2.transpose(-2, -1), offs=offsets)
        products = torch.empty_like(h)
        products[order] = h
        return F.linear(_combine_latent(weights, products.view(T, TOP_K, LATENT), L["latent_norm"]), L["expand"])

    # -- full pass -----------------------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, capture: Iterable[int] = (), moe_chunk: int = 16384):
        """``(final readout [T, H] BF16, {layer: mixer readout [T, H]})`` for one sequence ``input_ids [T]``."""
        capture = set(int(c) for c in capture)
        ids = input_ids.reshape(-1).to(self.device)
        T = ids.numel()
        streams = F.embedding(ids, self.embed_weight).float().unsqueeze(1).repeat(1, 3, 1).contiguous()
        taps = {}
        for idx, kind, has_moe in self.blocks:
            L = self.layers[idx]
            routed = None
            if has_moe:
                routed_in = self.read(streams, L["shortcut_read"], L["shortcut_norm"])
                routed = torch.cat(
                    [
                        self.routed_experts(L, routed_in[s : s + moe_chunk], dequantized=s > 0)
                        for s in range(0, T, moe_chunk)
                    ]
                )
            if kind in "M*":
                x = self.read(streams, L["mixer_conn"][0], L["mixer_norm"])
                if idx in capture:
                    taps[idx] = x
                y = self.gdp(L, x) if kind == "M" else self.attention(L, x)
                streams = self.write(streams, L["mixer_conn"], y)
                if not has_moe:
                    continue
            x = self.read(streams, L["ffn_conn"][0], L["ffn_norm"])
            w1, w2 = (L["w1"], L["w2"]) if kind == "-" else (L["sw1"], L["sw2"])
            y = F.linear(_relu2(F.linear(x, w1)), w2)
            streams = self.write(streams, L["ffn_conn"], y.float() + routed.float() if routed is not None else y)
        final = self.read(streams, self.readout, self.norm)
        if FINAL in capture:
            taps[FINAL] = final
        return final, taps

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """FP32 logits of BF16 hidden states (FP32 accumulation and output, as the reference unembedding)."""
        flat = hidden.reshape(-1, HIDDEN)
        return torch.mm(flat, self.lm_head_weight.t(), out_dtype=torch.float32).view(*hidden.shape[:-1], -1)


def load_nemochonk_text(path: str = DEFAULT_TARGET_PATH, device="cuda", verbose: bool = False) -> NemoChonkText:
    return NemoChonkText(path, device=device, verbose=verbose)
