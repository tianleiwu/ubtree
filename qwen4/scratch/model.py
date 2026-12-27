"""UBTree drafter variants for training from scratch on Qwen4-35B-A3B.

``ScratchDraftModel`` is ``UBTreeDFlash2DraftModel`` (causal block, sliding-window context, grouped dynamic convolutions,
CP bigram selector) plus optional extensions, read from ``dflash_config``:

* ``layer_types`` may mix ``sliding_attention`` and ``full_attention``; the latter see ``long_window`` context tokens (all
  without one). ORT's block attention kernel takes at most 8K keys;
* ``no_conv``: sublayers without the dynamic convolutions, as the published UBTree drafters have them;
* ``kv_reader_layers`` ``{draft layer: target layer}``: the layer has no context keys of its own. Its queries attend to the
  target's sparse-attention key/value cache at the rows the target's indexer selected for the last committed token, plus
  the keys of its own block. The contract (16 x 256 query heads, 2 KV heads, partial RoPE over 64 dims, a learned sink, an
  output gate, at most 1,536 selected + 512 local rows) is the one of DSpine2's reader, which has GPU kernels;
* ``bigram_selector.hidden_context`` 2: the selector's gate sees the hidden states of a depth and of the one before it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from specforge.modeling.draft.dflash2 import Qwen3DFlash2DecoderLayer
from specforge.modeling.draft.ubtree import _selector_config
from specforge.modeling.draft.ubtree_dflash2 import UBTreeDFlash2DraftModel

KV_ROWS = 2048  # rows read from the target cache
LOCAL_ROWS = 512  # of which the most recent ones
ROTARY_DIM = 64
ROPE_THETA = 1e7


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


def partial_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """``x [n, rows, heads, D]`` rotated in its first ``ROTARY_DIM`` channels (NeoX halves), ``positions [n, rows]``."""
    freq = 1.0 / (ROPE_THETA ** (torch.arange(0, ROTARY_DIM, 2, device=x.device).float() / ROTARY_DIM))
    angle = (positions.float()[..., None] * freq)[:, :, None]
    cos, sin = angle.cos(), angle.sin()
    a, b = x[..., :ROTARY_DIM].float().chunk(2, dim=-1)
    rotated = torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(x.dtype)
    return torch.cat([rotated, x[..., ROTARY_DIM:]], dim=-1)


class TargetKVReader(nn.Module):
    """Attention of a draft block over selected rows of the target's KV cache and the block's own earlier rows."""

    HEADS, KV_HEADS, DIM = 16, 2, 256

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, self.HEADS * 2 * self.DIM, bias=False)  # query | output gate
        self.k_proj = nn.Linear(hidden_size, self.KV_HEADS * self.DIM, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.KV_HEADS * self.DIM, bias=False)
        self.o_proj = nn.Linear(self.HEADS * self.DIM, hidden_size, bias=False)
        self.q_norm = RMSNorm(self.DIM, eps)
        self.k_norm = RMSNorm(self.DIM, eps)
        self.sink = nn.Parameter(torch.zeros(self.HEADS))

    def forward(self, x: torch.Tensor, kv: dict) -> torch.Tensor:
        """``x [n, rows, H]``; ``kv``: ``k``/``v`` ``[n, KV_ROWS, 2, 256]``, ``count [n]``, ``start [n]`` (anchor position)."""
        n, rows, _ = x.shape
        h, g, d = self.KV_HEADS, self.HEADS // self.KV_HEADS, self.DIM
        q, gate = self.q_proj(x).view(n, rows, self.HEADS, 2 * d).split(d, dim=-1)
        positions = kv["start"][:, None] + torch.arange(rows, device=x.device)
        q = partial_rope(self.q_norm(q), positions)
        k = partial_rope(self.k_norm(self.k_proj(x).view(n, rows, h, d)), positions)
        v = self.v_proj(x).view(n, rows, h, d)
        # KV heads become the batch; each has g x rows queries.
        q = q.view(n, rows, h, g, d).permute(0, 2, 1, 3, 4).reshape(n * h, 1, rows * g, d)
        zero = k.new_zeros(n * h, 1, 1, d)
        keys = torch.cat([kv["k"].to(k.dtype).transpose(1, 2).reshape(n * h, 1, -1, d),
                          k.transpose(1, 2).reshape(n * h, 1, rows, d), zero], dim=2)
        values = torch.cat([kv["v"].to(v.dtype).transpose(1, 2).reshape(n * h, 1, -1, d),
                            v.transpose(1, 2).reshape(n * h, 1, rows, d), zero], dim=2)
        slots = kv["k"].shape[1]
        history = torch.arange(slots, device=x.device) < kv["count"][:, None]
        row_of = torch.arange(rows * g, device=x.device) // g
        bias = q.new_zeros(n * h, 1, rows * g, slots + rows + 1)
        bias[..., :slots].masked_fill_(~history.repeat_interleave(h, 0)[:, None, None, :], float("-inf"))
        block = torch.arange(rows, device=x.device)[None] > row_of[:, None]
        bias[..., slots : slots + rows].masked_fill_(block, float("-inf"))
        sink = self.sink.to(q.dtype).view(h, g)[:, None, :].expand(h, rows, g).reshape(h, 1, rows * g, 1)
        bias = torch.cat([bias[..., :-1], sink.repeat(n, 1, 1, 1)], dim=-1)
        out = F.scaled_dot_product_attention(q, keys, values, attn_mask=bias, scale=d**-0.5)
        out = out.view(n, h, rows, g, d).permute(0, 2, 1, 3, 4).reshape(n, rows, self.HEADS, d)
        return self.o_proj((out * torch.sigmoid(gate)).reshape(n, rows, -1))


class ReaderAttention(nn.Module):
    """Drop-in for the self attention of a draft layer: reads ``kv_features[target layer]`` instead of draft context keys."""

    def __init__(self, config, target_layer: int, block: int) -> None:
        super().__init__()
        self.reader = TargetKVReader(int(config.hidden_size), float(config.rms_norm_eps))
        self.target_layer = int(target_layer)
        self.block = int(block)

    def forward(self, hidden_states, kv_features=None, **_unused):
        n = hidden_states.shape[1] // self.block
        out = self.reader(hidden_states.reshape(n, self.block, -1), kv_features[self.target_layer])
        return out.reshape(1, n * self.block, -1), None


class NoConv(nn.Module):
    """Stands in for ``DFlashGroupedConv`` where a layer has none."""

    def prepare(self, hidden_states):
        return hidden_states, None

    def finish(self, hidden_states, _coefficients):
        return hidden_states


class ScratchDraftModel(UBTreeDFlash2DraftModel):
    decoder_layer_class = Qwen3DFlash2DecoderLayer

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        selector = _selector_config(config)
        self.hidden_context = int(selector.get("hidden_context", 1))
        if self.hidden_context not in (1, 2):
            raise ValueError("bigram_selector.hidden_context must be 1 or 2")
        if self.hidden_context == 2:
            projection = nn.Linear(2 * config.hidden_size, self.bigram_selector.rank, bias=False)
            nn.init.normal_(projection.weight, std=config.initializer_range)
            self.bigram_selector.hidden_projection = projection

    @property
    def windows(self) -> dict[str, int | None]:
        """Context tokens of every layer type; None: all."""
        long = (self.config.dflash_config or {}).get("long_window")
        sizes = {"sliding_attention": self.sliding_window, "full_attention": long}
        return {kind: sizes[kind] for kind in set(self.layer_types)}

    @property
    def kv_layers(self) -> list[int]:
        return sorted(set(_reader_map(self.config).values()))

    def _build_decoder_layer(self, config, layer_idx, kernels):
        layer = super()._build_decoder_layer(config, layer_idx, kernels)
        if (config.dflash_config or {}).get("no_conv"):
            layer.attention_conv, layer.mlp_conv = NoConv(), NoConv()
        target_layer = _reader_map(config).get(layer_idx)
        if target_layer is not None:
            layer.self_attn = ReaderAttention(config, target_layer, self.block_size)
        return layer

    def selector_hidden(self, block_hidden: torch.Tensor) -> torch.Tensor:
        """The selector's input for depths 1..block-1 from the hidden states ``[n, block, H]`` of whole blocks."""
        hidden = block_hidden[:, 1:]
        return hidden if self.hidden_context == 1 else torch.cat([hidden, block_hidden[:, :-1]], dim=-1)


def _reader_map(config) -> dict[int, int]:
    readers = (config.dflash_config or {}).get("kv_reader_layers") or {}
    return {int(k): int(v) for k, v in readers.items()}


def load_scratch(path: str, dtype=torch.float32) -> ScratchDraftModel:
    """Loads a checkpoint without ``from_pretrained`` (which would re-run the weight initialization of custom modules)."""
    import json
    import os

    from safetensors.torch import load_file
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

    config = Qwen3Config.from_dict(json.load(open(os.path.join(path, "config.json"))))
    if getattr(config, "num_target_layers", None) is None:
        config.num_target_layers = 40
    model = ScratchDraftModel(config)
    model.load_state_dict(load_file(os.path.join(path, "model.safetensors")), strict=True)
    return cast_draft(model, dtype)


def cast_draft(model: ScratchDraftModel, dtype) -> ScratchDraftModel:
    """``model.to(dtype)`` except for the rotary frequencies: rounded to BF16, they turn far positions by whole radians."""
    exact = {name: buffer.clone() for name, buffer in model.rotary_emb.named_buffers()}
    model.to(dtype)
    for name, buffer in exact.items():
        setattr(model.rotary_emb, name, buffer)
    return model


def reader_rows(indices: torch.Tensor | None, anchors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Target cache rows an anchor's reader sees: ``(rows [n, KV_ROWS], count [n])``, valid ones first.

    ``indices [n, W]``: the indexer's token list (best block first, -1 padded) for the last committed row, ``anchor - 1``;
    None when every sequence position was selected (short sequences). Histories of at most ``KV_ROWS`` tokens are read whole,
    longer ones as the best ``KV_ROWS - LOCAL_ROWS`` selected rows before the local window and the last ``LOCAL_ROWS``."""
    columns = torch.arange(KV_ROWS, device=anchors.device)
    short = torch.where(columns < anchors[:, None], columns, 0)
    count = anchors.clamp(max=KV_ROWS)
    if indices is None:
        return short, count
    tail = anchors - LOCAL_ROWS
    valid = (indices >= 0) & (indices < tail[:, None])
    order = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)
    sparse = KV_ROWS - LOCAL_ROWS
    picked = indices.long().gather(1, order)[:, :sparse]
    n_sparse = valid.sum(1).clamp(max=sparse)
    rows = torch.zeros(len(anchors), KV_ROWS, dtype=torch.long, device=anchors.device)
    rows[:, :sparse] = torch.where(columns[:sparse] < n_sparse[:, None], picked, 0)
    offsets = columns[:LOCAL_ROWS]
    rows.scatter_(1, n_sparse[:, None] + offsets, (tail[:, None] + offsets).clamp(min=0))
    long = anchors > KV_ROWS
    return torch.where(long[:, None], rows, short), torch.where(long, n_sparse + LOCAL_ROWS, count)
