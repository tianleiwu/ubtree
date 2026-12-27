"""Qwen4 target that can also hand out the sparse-attention keys, values and selections of chosen layers."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from qwen4.model import Qwen4Text, load_qwen4_text
from qwen4.scratch.model import reader_rows
from qwen4.target import CAPTURE_LAYER_OUTPUT, DEFAULT_TARGET_PATH, Qwen4TextTarget


class KVCaptureText(Qwen4Text):
    capture_kv: tuple = ()

    def qsa_prefill(self, layer, x, cos, sin):
        if layer not in self.capture_kv:
            return super().qsa_prefill(layer, x, cos, sin)
        cfg = self.cfg
        length = x.shape[0]
        q, k, v, gate = self.qsa_project(layer, x, cos, sin)
        scale = cfg.head_dim**-0.5
        indices = None
        if length <= cfg.token_topk:
            from sgl_fa3 import flash_attn_varlen_func

            cu = torch.tensor([0, length], dtype=torch.int32, device=x.device)
            out = flash_attn_varlen_func(q, k, v, cu, cu, max_seqlen_q=length, max_seqlen_k=length, softmax_scale=scale,
                                         causal=True)
            out = out[0] if isinstance(out, tuple) else out
        else:
            from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_fwd_interface_triton

            indices = self.qsa_prefill_indices(layer, x, cos, sin)
            cu = torch.tensor([0, length], dtype=torch.int32, device=x.device)
            out = sparse_gqa_fwd_interface_triton(q, k, v, length, indices, cu, scale)
        self.captured[layer] = (k, v, indices)
        out = out.reshape(length, -1) * torch.sigmoid(gate)
        return F.linear(out, self.w[f"layers.{layer}.self_attn.o_proj.weight"])


# The served drafter's LM head keeps these rows only (GenAI ``fused_kernels.shrink_draft_head``): the most frequent tokens
# and the special tokens. Other tokens are never proposed, so training and evaluation use the same rows.
DRAFT_HEAD_TOKENS, DRAFT_HEAD_SPECIAL_TOKENS = 98304, 320


class ScratchTarget(Qwen4TextTarget):
    def draft_head(self, full: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(weight [R, H], token id of every row [R], row of every token or -1 [V])`` of the drafter's LM head: the
        served rows, or with ``full`` the whole vocabulary."""
        vocab = self.model.lm_head_weight.shape[0]
        if full:
            ids = torch.arange(vocab, device=self.device)
            return self.model.lm_head_weight, ids, ids
        kept = torch.cat([torch.arange(DRAFT_HEAD_TOKENS), torch.arange(vocab - DRAFT_HEAD_SPECIAL_TOKENS, vocab)])
        kept = kept.to(self.device)
        rows = torch.full((vocab,), -1, dtype=torch.long, device=self.device)
        rows[kept] = torch.arange(kept.numel(), device=self.device)
        return self.model.lm_head_weight[kept].contiguous(), kept, rows

    @torch.no_grad()
    def features(self, ids: torch.Tensor, taps, kv_layers=()) -> tuple[torch.Tensor, dict, dict]:
        """Final hidden ``[L, H]``, the taps ``{layer id: [L, H]}`` (serving contract: layer output) and the captured KV."""
        self.model.capture_kv, self.model.captured = tuple(kv_layers), {}
        inner = {t: t + 1 for t in taps}
        final, raw = self.model.forward(ids, [c for c in inner.values() if c < self.num_layers])
        out = {t: (final if c == self.num_layers else raw[c]) for t, c in inner.items()}
        captured, self.model.captured = self.model.captured, {}
        return final, out, captured


def gather_kv(captured: dict, layers, anchors: torch.Tensor) -> dict:
    """Per reader target layer: the cache rows of every anchor (``kv_features`` of ``ScratchDraftModel``)."""
    out = {}
    for layer in layers:
        k, v, indices = captured[layer]
        rows, count = reader_rows(None if indices is None else indices[(anchors - 1).clamp(min=0)], anchors)
        used = max(1, int(count.max()))
        rows = rows[:, :used]
        out[layer] = {"k": k[rows], "v": v[rows], "count": count, "start": anchors}
    return out


def load_target(path: str = DEFAULT_TARGET_PATH, *, device="cuda", ngram_device=None) -> ScratchTarget:
    model = load_qwen4_text(path, device=device, ngram_device=ngram_device)
    model.__class__ = KVCaptureText
    model.captured = {}
    if ngram_device is not None and str(ngram_device) == "cpu":
        assert math.prod(next(iter(model.ngram_table.values())).shape) > 0
    return ScratchTarget(model)


__all__ = ["CAPTURE_LAYER_OUTPUT", "KVCaptureText", "ScratchTarget", "gather_kv", "load_target"]
