"""Qwen4-35B-A3B text decoder with ``Qwen4ExpTextModel`` semantics, for teacher forcing.

Loads the BF16 safetensors directly (text weights only: no vision tower, no MTP) and runs one sequence
at a time with fast kernels:

* Gated DeltaNet (30 layers): SGLang's FLA chunk kernel (state layout ``[N, H, V, K]``);
* QSA sparse attention (10 layers): the HF indexer semantics (mean-pooled 4-token key blocks,
  ``k_layernorm`` and RoPE at the block start, top-512 blocks by ``sum_h relu(q_h . k_b) / sqrt(d)``,
  plus the incomplete tail). FA3 runs when every visible token is selected (``L <= 2051``), otherwise
  SGLang's sparse GQA kernel over per-query token indices;
* MoE: grouped GEMMs;
* PLE (decoder layer 1): hashed 2/3-gram embeddings over the EOS-segmented token history plus a dilated
  short convolution, added to every hyper-connection stream.

``forward`` returns the final hyper-connection mix (the ``lm_head`` input) and, for every requested
layer, the DFlash tap: the mixed, normalized input of that layer's attention stage (SGLang
``attn_boundary.prepare``; HF ``attn_hyper_connection(hidden)[0]``).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Iterable, Optional

import torch
import torch.nn.functional as F

DEFAULT_TARGET_PATH = os.environ.get("QWEN4_TARGET_PATH", "/data/models/Qwen4-35B-A3B")
DEFAULT_DRAFT_PATH = os.environ.get("QWEN4_DRAFT_PATH", "/data/models/Qwen4-35B-A3B-Dflash2")
TEXT_PREFIX = "model.language_model."


@dataclass
class Qwen4TextConfig:
    hidden: int
    num_layers: int
    layer_types: list
    vocab: int
    hc_count: int
    hc_lowrank: int
    eps: float
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    idx_heads: int
    idx_head_dim: int
    idx_budget: int
    idx_ratio: int
    lin_k_heads: int
    lin_v_heads: int
    lin_k_dim: int
    lin_v_dim: int
    conv_kernel: int
    num_experts: int
    top_k: int
    moe_inter: int
    shared_inter: int
    norm_topk_prob: bool
    ple_layers: list
    ple_embed_dim: int
    ple_conv_kernel: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_base: int
    ngram_divisor: int
    seed: int
    eos: int
    raw: dict = field(default_factory=dict)

    @classmethod
    def from_pretrained(cls, path: str = DEFAULT_TARGET_PATH) -> "Qwen4TextConfig":
        config = json.load(open(os.path.join(path, "config.json")))
        text = config.get("text_config", config)
        eos = text.get("eos_token_id")
        rope = text.get("rope_parameters") or {}
        partial = float(rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 1.0)))
        return cls(
            hidden=int(text["hidden_size"]),
            num_layers=int(text["num_hidden_layers"]),
            layer_types=list(text["layer_types"]),
            vocab=int(text["vocab_size"]),
            hc_count=int(text["hc_count"]),
            hc_lowrank=int(text["hc_lowrank"]),
            eps=float(text["rms_norm_eps"]),
            num_heads=int(text["num_attention_heads"]),
            num_kv_heads=int(text["num_key_value_heads"]),
            head_dim=int(text["head_dim"]),
            rotary_dim=int(int(text["head_dim"]) * partial),
            rope_theta=float(rope.get("rope_theta", text.get("rope_theta", 10000.0))),
            idx_heads=int(text["indexer_n_heads"]),
            idx_head_dim=int(text["indexer_head_dim"]),
            idx_budget=int(text["indexer_budget"]),
            idx_ratio=int(text["indexer_compress_ratio"]),
            lin_k_heads=int(text["linear_num_key_heads"]),
            lin_v_heads=int(text["linear_num_value_heads"]),
            lin_k_dim=int(text["linear_key_head_dim"]),
            lin_v_dim=int(text["linear_value_head_dim"]),
            conv_kernel=int(text["linear_conv_kernel_dim"]),
            num_experts=int(text["num_experts"]),
            top_k=int(text["num_experts_per_tok"]),
            moe_inter=int(text["moe_intermediate_size"]),
            shared_inter=int(text["shared_expert_intermediate_size"]),
            norm_topk_prob=bool(text.get("norm_topk_prob", True)),
            # HF: decoder layer i hosts a PLE when i + 1 is listed in ple_layer_ids.
            ple_layers=[int(i) - 1 for i in text.get("ple_layer_ids") or []],
            ple_embed_dim=int(text["ple_embed_dim"]),
            ple_conv_kernel=int(text["ple_conv_kernel_size"]),
            ngram_size=int(text["ngram_size"]),
            heads_per_ngram=int(text["heads_per_ngram"]),
            ngram_vocab_base=int(text["ngram_vocab_size_base"]),
            ngram_divisor=int(text["make_ngram_vocab_size_divisible_by"]),
            seed=int(text.get("seed", 1234)),
            eos=int(eos[0] if isinstance(eos, list) else eos),
            raw=text,
        )

    @property
    def block_topk(self) -> int:
        return self.idx_budget // self.idx_ratio

    @property
    def token_topk(self) -> int:
        """Width of a QSA query's token index list: budget plus the incomplete tail block."""

        return self.idx_budget + self.idx_ratio - 1


# ---------------------------------------------------------------------------------------------------
# Weights


def load_text_weights(
    path: str,
    device: torch.device | str,
    *,
    ngram_device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Text decoder + ``lm_head`` tensors keyed without the ``model.language_model.`` prefix.

    The PLE n-gram table ships as 128 contiguous row shards; they are concatenated into
    ``layers.<i>.ple.ple_embedding.ngram_embedding.weight`` on ``ngram_device`` (default: ``device``).
    """

    from safetensors import safe_open

    index = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
    by_file: dict[str, list[str]] = {}
    for name, filename in index.items():
        if name.startswith(TEXT_PREFIX) or name == "lm_head.weight":
            by_file.setdefault(filename, []).append(name)
    shards: dict[str, dict[int, str]] = {}
    for name in index:
        if ".ngram_embedding.shard_" in name and name.startswith(TEXT_PREFIX):
            prefix, rest = name[len(TEXT_PREFIX) :].split(".ngram_embedding.shard_")
            shards.setdefault(prefix, {})[int(rest.split(".")[0])] = name
    ngram_device = torch.device(ngram_device or device)
    tensors: dict[str, torch.Tensor] = {}
    ngram_tables: dict[str, torch.Tensor] = {}
    shard_rows: dict[str, int] = {}
    for filename, names in sorted(by_file.items()):
        with safe_open(os.path.join(path, filename), framework="pt", device="cpu") as handle:
            for name in names:
                key = name[len(TEXT_PREFIX) :] if name.startswith(TEXT_PREFIX) else name
                if ".ngram_embedding.shard_" in key:
                    prefix, rest = key.split(".ngram_embedding.shard_")
                    shard = int(rest.split(".")[0])
                    tensor = handle.get_tensor(name)
                    if prefix not in ngram_tables:
                        rows = tensor.shape[0]
                        shard_rows[prefix] = rows
                        ngram_tables[prefix] = torch.empty(
                            (rows * len(shards[prefix]), tensor.shape[1]), dtype=dtype, device=ngram_device
                        )
                    start = shard * shard_rows[prefix]
                    ngram_tables[prefix][start : start + tensor.shape[0]].copy_(tensor)
                    continue
                tensor = handle.get_tensor(name)
                if tensor.is_floating_point():
                    tensor = tensor.to(dtype)
                tensors[key] = tensor.to(device, non_blocking=True)
    for prefix, table in ngram_tables.items():
        tensors[f"{prefix}.ngram_embedding.weight"] = table
    torch.cuda.synchronize()
    return tensors


# ---------------------------------------------------------------------------------------------------
# Elementwise pieces (HF numerics: FP32 norms, BF16 elsewhere)


def rms_norm_1p(x: torch.Tensor, weight: torch.Tensor, eps: float, group: Optional[int] = None) -> torch.Tensor:
    """``Qwen4ExpTextRMSNorm``: ``norm(x) * (1 + w)`` in FP32, optionally per ``group``-wide slice."""

    xf = x.float()
    if group is not None:
        xf = xf.unflatten(-1, (-1, group))
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group is not None:
        out = out.flatten(-2)
    return (out * (1.0 + weight.float())).to(x.dtype)


def rms_norm_gated(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``Qwen4ExpTextRMSNormGated`` with the sigmoid output gate."""

    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    out = weight * xf.to(dtype)
    return (out * torch.sigmoid(gate.float())).to(dtype)


class Rope:
    """Partial NeoX RoPE (first ``rotary_dim`` channels). Text-only MRoPE with equal t/h/w positions
    reduces to standard RoPE."""

    def __init__(self, rotary_dim: int, theta: float, device) -> None:
        self.rotary_dim = rotary_dim
        self.inv_freq = 1.0 / (
            theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.int64, device=device).float() / rotary_dim)
        )

    def cos_sin(self, positions: torch.Tensor, dtype: torch.dtype):
        freqs = positions.float()[:, None] * self.inv_freq[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    @staticmethod
    def apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """``x`` is ``[T, H, D]``; ``cos``/``sin`` are ``[T, rotary_dim]``."""

        rd = cos.shape[-1]
        rot, rest = x[..., :rd], x[..., rd:]
        cos, sin = cos[:, None, :], sin[:, None, :]
        half = rd // 2
        rotated = torch.cat([-rot[..., half:], rot[..., :half]], dim=-1)
        return torch.cat([rot * cos + rotated * sin, rest], dim=-1)


# ---------------------------------------------------------------------------------------------------
# PLE n-gram hashing (exactly HF Qwen4ExpTextNGramEmbedding)


class NGramHasher:
    def __init__(self, cfg: Qwen4TextConfig, ple_layer_index: int, device) -> None:
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (
            _build_layer_multipliers,
            _find_nth_prime_after,
        )

        self.ngram_size = cfg.ngram_size
        self.context_len = cfg.ngram_size - 1
        self.heads_per_ngram = cfg.heads_per_ngram
        heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
        sizes, offsets, total = [], [], 0
        for head in range(heads):
            size = _find_nth_prime_after(cfg.ngram_vocab_base - 1, ple_layer_index * heads + head + 1)
            sizes.append(size)
            offsets.append(total)
            total += size
        self.vocab_sizes = torch.tensor(sizes, dtype=torch.long, device=device)
        self.offsets = torch.tensor(offsets, dtype=torch.long, device=device)
        self.multipliers = _build_layer_multipliers(cfg.vocab, cfg.ngram_size, ple_layer_index, cfg.seed).to(device)
        self.eos = cfg.eos
        self.num_heads = heads

    def shifted_history(self, history: torch.Tensor, shift: int) -> torch.Tensor:
        """``_shift_right_ignore_eos`` for one 1D token history: a token sees ``shift`` tokens back only
        within its EOS-delimited segment (the EOS token ends its segment); otherwise EOS."""

        if shift == 0:
            return history
        length = history.numel()
        positions = torch.arange(length, device=history.device)
        eos_positions = torch.where(history == self.eos, positions, -1)
        inclusive = torch.cummax(eos_positions, dim=0).values
        previous = torch.cat([eos_positions.new_full((1,), -1), inclusive[:-1]])
        in_segment = positions - (previous + 1)
        source = positions - shift
        shifted = history[source.clamp_min(0)]
        valid = (in_segment >= shift) & (source >= 0)
        return torch.where(valid, shifted, torch.full_like(history, self.eos))

    def ids_from_shifted(self, shifted: list[torch.Tensor]) -> torch.Tensor:
        """``shifted[s]`` = token ``s`` steps back (EOS when unavailable), all ``[...]`` int64.
        Returns ``[..., heads]`` row ids into the concatenated n-gram table."""

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            mixed = shifted[0] * self.multipliers[0]
            for position in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[position] * self.multipliers[position])
            sizes = self.vocab_sizes[start : start + self.heads_per_ngram]
            offsets = self.offsets[start : start + self.heads_per_ngram]
            blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes) + offsets)
        return torch.cat(blocks, dim=-1)

    def sequence_ids(self, tokens: torch.Tensor, previous: Optional[torch.Tensor] = None) -> torch.Tensor:
        """n-gram row ids ``[T, heads]`` for a 1D token run continuing ``previous`` (the last
        ``context_len`` tokens before it; EOS-filled at the start of a sequence)."""

        tokens = tokens.long()
        if previous is None:
            previous = tokens.new_full((self.context_len,), self.eos)
        history = torch.cat([previous.long(), tokens])
        shifted = [self.shifted_history(history, s) for s in range(self.ngram_size)]
        return self.ids_from_shifted(shifted)[-tokens.numel() :]


# ---------------------------------------------------------------------------------------------------
# Model


class Qwen4Text:
    """Frozen Qwen4 text decoder. ``w`` holds every tensor (see ``load_text_weights``)."""

    def __init__(self, cfg: Qwen4TextConfig, weights: dict[str, torch.Tensor], device) -> None:
        self.cfg = cfg
        self.w = weights
        self.device = torch.device(device)
        self.rope = Rope(cfg.rotary_dim, cfg.rope_theta, self.device)
        self.force_sparse_kernel = False  # tests: use the sparse GQA kernel even when every token is selected
        self.ple_hashers = {
            layer: NGramHasher(cfg, index, self.device) for index, layer in enumerate(sorted(cfg.ple_layers))
        }
        self.ngram_table = {
            layer: weights[f"layers.{layer}.ple.ple_embedding.ngram_embedding.weight"] for layer in cfg.ple_layers
        }
        # Grouped GEMMs take [E, in, out] weights.
        self.expert_w13 = {}
        self.expert_w2 = {}
        for layer in range(cfg.num_layers):
            self.expert_w13[layer] = weights[f"layers.{layer}.mlp.experts.gate_up_proj"]
            self.expert_w2[layer] = weights[f"layers.{layer}.mlp.experts.down_proj"]

    # -- basic accessors ---------------------------------------------------------------------------
    @property
    def embed_weight(self) -> torch.Tensor:
        return self.w["embed_tokens.weight"]

    @property
    def lm_head_weight(self) -> torch.Tensor:
        return self.w["lm_head.weight"]

    def p(self, name: str) -> torch.Tensor:
        return self.w[name]

    # -- hyper-connections -------------------------------------------------------------------------
    def gated_read(self, x: torch.Tensor, prefix: str, combine: bool = True):
        """``Qwen4ExpTextGatedResidual``: (mixed input, injection weights) from the streams ``x``."""

        cfg = self.cfg
        normed = rms_norm_1p(x, self.w[f"{prefix}.hc_norm.weight"], cfg.eps, group=cfg.hidden)
        mix = F.silu(F.linear(normed, self.w[f"{prefix}.input_mix_weight_down.weight"]) / cfg.hc_count)
        mix = torch.sigmoid(F.linear(mix, self.w[f"{prefix}.input_mix_weight_up.weight"]))
        mixed = (
            mix.unflatten(-1, (cfg.hc_count, cfg.hidden)) * normed.unflatten(-1, (cfg.hc_count, cfg.hidden))
        ).mean(dim=-2)
        if not combine:
            return mixed
        inject = 2 * torch.sigmoid(F.linear(normed, self.w[f"{prefix}.block_inject_weight.weight"]) / cfg.hc_count)
        return mixed, inject

    @staticmethod
    def inject(x: torch.Tensor, out: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return x + (out.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)

    # -- PLE ---------------------------------------------------------------------------------------
    def ple_values(self, layer: int, streams: torch.Tensor, ngram_ids: torch.Tensor):
        """Gated PLE values before the short conv: ``(gated_value [T, hc*H], conv_input [T, hc*H])``."""

        cfg = self.cfg
        prefix = f"layers.{layer}.ple"
        table = self.ngram_table[layer]
        flat = ngram_ids.reshape(-1)
        if table.device != streams.device:
            rows = table.index_select(0, flat.to(table.device)).to(streams.device, non_blocking=True)
        else:
            rows = table.index_select(0, flat)
        embeddings = rows.reshape(*ngram_ids.shape[:-1], -1)
        key = rms_norm_1p(
            F.linear(embeddings, self.w[f"{prefix}.key_proj.weight"]), self.w[f"{prefix}.norm_key.weight"],
            cfg.eps, group=cfg.hidden,
        ).unflatten(-1, (cfg.hc_count, cfg.hidden))
        value = F.linear(embeddings, self.w[f"{prefix}.value_proj.weight"])
        query = rms_norm_1p(streams, self.w[f"{prefix}.norm_query.weight"], cfg.eps, group=cfg.hidden).unflatten(
            -1, (cfg.hc_count, cfg.hidden)
        )
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(cfg.hidden)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * value.unsqueeze(-2)
        normed = rms_norm_1p(gated.flatten(-2), self.w[f"{prefix}.norm_conv.weight"], cfg.eps, group=cfg.hidden)
        return gated.flatten(-2), normed

    def ple_prefill(self, layer: int, streams: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        ids = self.ple_hashers[layer].sequence_ids(tokens)
        gated, normed = self.ple_values(layer, streams, ids)
        weight = self.w[f"layers.{layer}.ple.conv1d.weight"]  # [C, 1, K]
        dilation = cfg.ngram_size
        state_len = (cfg.ple_conv_kernel - 1) * dilation
        x = F.pad(normed.t().unsqueeze(0), (state_len, 0))
        conv = F.silu(F.conv1d(x, weight, groups=weight.shape[0], dilation=dilation))[0].t()
        return gated + conv

    # -- Gated DeltaNet ----------------------------------------------------------------------------
    def gdn_project(self, layer: int, x: torch.Tensor):
        prefix = f"layers.{layer}.linear_attn"
        qkv = F.linear(x, self.w[f"{prefix}.in_proj_qkv.weight"])
        z = F.linear(x, self.w[f"{prefix}.in_proj_z.weight"])
        b = F.linear(x, self.w[f"{prefix}.in_proj_b.weight"])
        a = F.linear(x, self.w[f"{prefix}.in_proj_a.weight"])
        return qkv, z, b, a

    def gdn_gates(self, layer: int, b: torch.Tensor, a: torch.Tensor):
        prefix = f"layers.{layer}.linear_attn"
        beta = b.sigmoid()
        g = -self.w[f"{prefix}.A_log"].float().exp() * F.softplus(a.float() + self.w[f"{prefix}.dt_bias"])
        return g, beta

    def gdn_split(self, qkv: torch.Tensor):
        cfg = self.cfg
        key_dim = cfg.lin_k_heads * cfg.lin_k_dim
        q, k, v = torch.split(qkv, [key_dim, key_dim, cfg.lin_v_heads * cfg.lin_v_dim], dim=-1)
        rep = cfg.lin_v_heads // cfg.lin_k_heads
        q = q.unflatten(-1, (cfg.lin_k_heads, cfg.lin_k_dim)).repeat_interleave(rep, dim=-2)
        k = k.unflatten(-1, (cfg.lin_k_heads, cfg.lin_k_dim)).repeat_interleave(rep, dim=-2)
        v = v.unflatten(-1, (cfg.lin_v_heads, cfg.lin_v_dim))
        return q, k, v

    def gdn_output(self, layer: int, core: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        prefix = f"layers.{layer}.linear_attn"
        shape = core.shape
        out = rms_norm_gated(
            core.reshape(-1, cfg.lin_v_dim), z.reshape(-1, cfg.lin_v_dim), self.w[f"{prefix}.norm.weight"], cfg.eps
        ).reshape(*shape[:-2], -1)
        return F.linear(out, self.w[f"{prefix}.out_proj.weight"])

    def gdn_prefill(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule

        cfg = self.cfg
        length = x.shape[0]
        qkv, z, b, a = self.gdn_project(layer, x)
        weight = self.w[f"layers.{layer}.linear_attn.conv1d.weight"]  # [C, 1, K]
        conv_in = F.pad(qkv.t().unsqueeze(0), (cfg.conv_kernel - 1, 0))
        qkv = F.silu(F.conv1d(conv_in, weight, groups=weight.shape[0]))[0].t()
        q, k, v = self.gdn_split(qkv)
        g, beta = self.gdn_gates(layer, b, a)
        state = torch.zeros(
            (1, cfg.lin_v_heads, cfg.lin_v_dim, cfg.lin_k_dim), dtype=torch.float32, device=x.device
        )
        cu = torch.tensor([0, length], dtype=torch.long, device=x.device)
        core = chunk_gated_delta_rule(
            q=q.unsqueeze(0).contiguous(),
            k=k.unsqueeze(0).contiguous(),
            v=v.unsqueeze(0).contiguous(),
            g=g.unsqueeze(0).contiguous(),
            beta=beta.unsqueeze(0).contiguous(),
            scale=cfg.lin_k_dim**-0.5,
            initial_state=state,
            initial_state_indices=torch.zeros(1, dtype=torch.int32, device=x.device),
            cu_seqlens=cu,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
        )[0]
        z = z.unflatten(-1, (cfg.lin_v_heads, cfg.lin_v_dim))
        return self.gdn_output(layer, core[0], z)

    # -- QSA ---------------------------------------------------------------------------------------
    def qsa_project(self, layer: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        cfg = self.cfg
        prefix = f"layers.{layer}.self_attn"
        q_gate = F.linear(x, self.w[f"{prefix}.q_proj.weight"]).unflatten(-1, (cfg.num_heads, 2 * cfg.head_dim))
        q, gate = q_gate[..., : cfg.head_dim], q_gate[..., cfg.head_dim :]
        k = F.linear(x, self.w[f"{prefix}.k_proj.weight"]).unflatten(-1, (cfg.num_kv_heads, cfg.head_dim))
        v = F.linear(x, self.w[f"{prefix}.v_proj.weight"]).unflatten(-1, (cfg.num_kv_heads, cfg.head_dim))
        q = rms_norm_1p(q, self.w[f"{prefix}.q_norm.weight"], cfg.eps)
        k = rms_norm_1p(k, self.w[f"{prefix}.k_norm.weight"], cfg.eps)
        q = Rope.apply(q, cos, sin)
        k = Rope.apply(k, cos, sin)
        return q.contiguous(), k.contiguous(), v.contiguous(), gate.reshape(*x.shape[:-1], -1)

    def qsa_index_project(self, layer: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """Indexer query ``[T, Hi, D]`` (normed + RoPE) and raw token keys ``[T, D]``."""

        cfg = self.cfg
        prefix = f"layers.{layer}.self_attn.indexer"
        qk = F.linear(x, self.w[f"{prefix}.index_qk_proj.weight"])
        q = qk[..., : cfg.idx_heads * cfg.idx_head_dim].unflatten(-1, (cfg.idx_heads, cfg.idx_head_dim))
        raw_keys = qk[..., cfg.idx_heads * cfg.idx_head_dim :]
        q = Rope.apply(rms_norm_1p(q, self.w[f"{prefix}.q_layernorm.weight"], cfg.eps), cos, sin)
        return q, raw_keys

    def qsa_block_keys(self, layer: int, raw_keys: torch.Tensor, block_starts: torch.Tensor) -> torch.Tensor:
        """Pooled, normed, rotated block keys ``[B, D]`` from complete groups ``raw_keys [B, ratio, D]``."""

        cfg = self.cfg
        pooled = raw_keys.float().mean(dim=1).to(raw_keys.dtype)
        normed = rms_norm_1p(pooled, self.w[f"layers.{layer}.self_attn.indexer.k_layernorm.weight"], cfg.eps)
        cos, sin = self.rope.cos_sin(block_starts, normed.dtype)
        return Rope.apply(normed.unsqueeze(1), cos, sin).squeeze(1)

    def qsa_scores(self, q: torch.Tensor, block_keys: torch.Tensor) -> torch.Tensor:
        """``sum_h relu(q_h . k_b) / sqrt(D)`` in FP32: ``[T, Hi, D] x [B, D] -> [T, B]``."""

        scores = torch.einsum("thd,bd->tbh", q.float(), block_keys.float())
        return torch.relu(scores).sum(dim=-1) / math.sqrt(self.cfg.idx_head_dim)

    def qsa_prefill_indices(self, layer: int, x: torch.Tensor, cos, sin, chunk: int = 2048) -> torch.Tensor:
        """Per-query token index lists ``[T, budget + ratio - 1]`` (valid first, -1 padded)."""

        cfg = self.cfg
        length = x.shape[0]
        ratio = cfg.idx_ratio
        q, raw_keys = self.qsa_index_project(layer, x, cos, sin)
        num_blocks = length // ratio
        starts = torch.arange(num_blocks, device=x.device) * ratio
        block_keys = self.qsa_block_keys(layer, raw_keys[: num_blocks * ratio].view(num_blocks, ratio, -1), starts)
        width = cfg.token_topk
        out = torch.full((length, width), -1, dtype=torch.int32, device=x.device)
        take = min(cfg.block_topk, num_blocks)
        offsets = torch.arange(ratio, device=x.device)
        tail_offsets = torch.arange(ratio - 1, device=x.device)
        for begin in range(0, length, chunk):
            end = min(length, begin + chunk)
            positions = torch.arange(begin, end, device=x.device)
            complete = (positions + 1) // ratio
            scores = self.qsa_scores(q[begin:end], block_keys)
            scores = scores.masked_fill(torch.arange(num_blocks, device=x.device)[None, :] >= complete[:, None], float("-inf"))
            values, blocks = scores.topk(take, dim=-1)
            tokens = (blocks[..., None] * ratio + offsets).flatten(-2)
            tokens = torch.where(torch.isfinite(values).repeat_interleave(ratio, dim=-1), tokens, -1)
            tail = (complete * ratio)[:, None] + tail_offsets
            tail = torch.where(tail <= positions[:, None], tail, -1)
            merged = torch.cat([tokens, tail], dim=-1)
            order = torch.argsort((merged < 0).to(torch.int8), dim=-1, stable=True)
            merged = merged.gather(1, order)
            out[begin:end, : merged.shape[1]] = merged.to(torch.int32)
        return out

    def qsa_prefill(self, layer: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        length = x.shape[0]
        q, k, v, gate = self.qsa_project(layer, x, cos, sin)
        scale = cfg.head_dim**-0.5
        if length <= cfg.token_topk and not self.force_sparse_kernel:
            from sgl_fa3 import flash_attn_varlen_func

            cu = torch.tensor([0, length], dtype=torch.int32, device=x.device)
            out = flash_attn_varlen_func(
                q, k, v, cu, cu, max_seqlen_q=length, max_seqlen_k=length, softmax_scale=scale, causal=True
            )
            if isinstance(out, tuple):
                out = out[0]
        else:
            from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_fwd_interface_triton

            indices = self.qsa_prefill_indices(layer, x, cos, sin)
            cu = torch.tensor([0, length], dtype=torch.int32, device=x.device)
            out = sparse_gqa_fwd_interface_triton(q, k, v, length, indices, cu, scale)
        out = out.reshape(length, -1) * torch.sigmoid(gate)
        return F.linear(out, self.w[f"layers.{layer}.self_attn.o_proj.weight"])

    # -- MoE ---------------------------------------------------------------------------------------
    def route(self, layer: int, x: torch.Tensor):
        cfg = self.cfg
        logits = F.linear(x, self.w[f"layers.{layer}.mlp.gate.weight"])
        probs = torch.softmax(logits, dim=-1, dtype=torch.float)
        weights, experts = torch.topk(probs, cfg.top_k, dim=-1)
        if cfg.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights.to(logits.dtype), experts

    def shared_expert(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        prefix = f"layers.{layer}.mlp"
        gate = F.linear(x, self.w[f"{prefix}.shared_expert.gate_proj.weight"])
        up = F.linear(x, self.w[f"{prefix}.shared_expert.up_proj.weight"])
        out = F.linear(F.silu(gate) * up, self.w[f"{prefix}.shared_expert.down_proj.weight"])
        return torch.sigmoid(F.linear(x, self.w[f"{prefix}.shared_expert_gate.weight"])) * out

    def experts_grouped(self, layer: int, x: torch.Tensor, weights: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
        from transformers.integrations.moe import _grouped_mm

        cfg = self.cfg
        top_k = experts.shape[-1]
        flat = experts.reshape(-1)
        sorted_experts, perm = torch.sort(flat)
        rows = perm // top_k
        counts = torch.histc(sorted_experts.int(), bins=cfg.num_experts, min=0, max=cfg.num_experts - 1)
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        hidden = _grouped_mm(x[rows], self.expert_w13[layer].transpose(-2, -1), offsets)
        gate, up = hidden.chunk(2, dim=-1)
        hidden = _grouped_mm(F.silu(gate) * up, self.expert_w2[layer].transpose(-2, -1), offsets)
        hidden = hidden.float() * weights.reshape(-1)[perm, None].float()
        # Deterministic FP32 combine (a BF16 atomic index_add would make runs differ by routing flips).
        contributions = torch.empty_like(hidden)
        contributions[perm] = hidden
        return contributions.view(-1, top_k, x.shape[-1]).sum(dim=1).to(x.dtype)

    def moe(self, layer: int, x: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
        outputs = []
        for begin in range(0, x.shape[0], chunk):
            piece = x[begin : begin + chunk]
            weights, experts = self.route(layer, piece)
            outputs.append(self.experts_grouped(layer, piece, weights, experts) + self.shared_expert(layer, piece))
        return torch.cat(outputs) if len(outputs) > 1 else outputs[0]

    # -- full pass ---------------------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, capture_layers: Iterable[int] = (), stream_hook=None):
        """Teacher-forced pass over one sequence ``input_ids [L]`` from position 0.

        Returns ``(final [L, H], taps)`` where ``taps[i]`` is the DFlash tap of layer ``i``.
        ``stream_hook(layer, streams)`` sees the hyper-connection streams entering every layer.
        """

        cfg = self.cfg
        capture = set(int(i) for i in capture_layers)
        ids = input_ids.reshape(-1).to(self.device)
        length = ids.numel()
        positions = torch.arange(length, device=self.device)
        hidden = F.embedding(ids, self.embed_weight)
        cos, sin = self.rope.cos_sin(positions, hidden.dtype)
        streams = hidden.repeat(1, cfg.hc_count)
        taps: dict[int, torch.Tensor] = {}
        for layer in range(cfg.num_layers):
            if stream_hook is not None:
                stream_hook(layer, streams)
            streams, mixed = self.layer_prefill(layer, streams, ids, cos, sin)
            if layer in capture:
                taps[layer] = mixed
        final = self.gated_read(streams, "hyper_connection_mixer", combine=False)
        return final, taps

    def layer_prefill(self, layer: int, streams: torch.Tensor, ids: torch.Tensor, cos, sin):
        """One decoder layer over a whole sequence: ``(new streams, attention-stage mixed input)``."""

        cfg = self.cfg
        if layer in self.ple_hashers:
            streams = streams + self.ple_prefill(layer, streams, ids)
        mixed, inject = self.gated_read(streams, f"layers.{layer}.attn_hyper_connection")
        if cfg.layer_types[layer] == "linear_attention":
            out = self.gdn_prefill(layer, mixed)
        else:
            out = self.qsa_prefill(layer, mixed, cos, sin)
        streams = self.inject(streams, out, inject)
        ffn_in, inject = self.gated_read(streams, f"layers.{layer}.mlp_hyper_connection")
        streams = self.inject(streams, self.moe(layer, ffn_in), inject)
        return streams, mixed

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.lm_head_weight)


def load_qwen4_text(
    path: str = DEFAULT_TARGET_PATH,
    *,
    device: torch.device | str = "cuda",
    ngram_device: Optional[torch.device | str] = None,
) -> Qwen4Text:
    cfg = Qwen4TextConfig.from_pretrained(path)
    weights = load_text_weights(path, device, ngram_device=ngram_device)
    return Qwen4Text(cfg, weights, device)
