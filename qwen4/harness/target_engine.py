"""Static-cache Qwen4-35B-A3B target for prefill and tree verification (PyTorch harness).

Verification runs ``N`` tree nodes per request (node 0 = the root: the last committed-but-unprocessed token;
nodes in topological order, ``parents[0] = -1``). Every sequence-mixing part of the model follows the tree, so a
node at depth ``d`` sees exactly what sequential decoding of its root-to-node path would:

* PLE (decoder layer 1): its 2/3-gram ids and its dilated short convolution (distances 3, 6, 9) read ancestors,
  falling back to the committed history (EOS segmentation as in HF);
* Gated DeltaNet (30 layers): the causal conv (distances 1..3) reads ancestors / the committed conv state; the
  recurrence runs SGLang's tree verify kernel (parent pointers, per-node intermediate states);
* QSA (10 layers): per-node index lists over logical positions -- the committed prefix plus the node's path when
  every complete block fits the 512-block budget (``dense``), else top-512 blocks among the committed blocks and
  the blocks mixing the committed tail with the path, plus the tail (``sparse``) -- read by SGLang's split-K
  sparse GQA kernel. Node keys/values (and raw indexer keys) live at scratch positions ``P + node`` until commit.

After the walk, :meth:`commit_device` keeps the accepted path (inside the verify graph): GDN states from the
intermediate buffer, conv / PLE histories, K/V and indexer keys moved to ``P..P+M-1`` and the pooled keys of
newly completed blocks. All verify inputs are device tensors with static shapes (one CUDA graph per
(batch, nodes, mode)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F

from muse.harness.target_engine import GraphCache
from qwen4.model import Rope, rms_norm_1p


@dataclass
class VerifyOutput:
    final_hidden: torch.Tensor  # [B, N, H]
    aux: torch.Tensor  # [B, N, len(capture) * H]
    extra: tuple = ()


MAX_HISTORY = 9  # PLE conv reach: (kernel - 1) * dilation


class Qwen4TargetEngine:
    def __init__(
        self,
        target,
        *,
        max_batch: int,
        max_len: int,
        capture_layers: Sequence[int],
        max_nodes: int = 64,
        max_depth: int = 15,
        prefill_chunk: int = 8192,
        use_graphs: bool = True,
        moe_backend: str = "grouped",
        fused: bool = True,
    ) -> None:
        self.target = target
        self.model = target.model
        cfg = target.config
        self.cfg = cfg
        self.device = target.device
        self.max_batch = int(max_batch)
        self.max_len = int(max_len)
        self.max_nodes = int(max_nodes)
        self.max_depth = int(max_depth)
        self.boundary = self.max_depth + 1  # tree depth limit seen by the decoder
        self.prefill_chunk = int(prefill_chunk)
        self.capture = list(capture_layers)  # decoder layers whose attention-stage mix is a DFlash tap
        self.capture_set = set(self.capture)
        self.moe_backend = moe_backend
        self.gdn_layers = [i for i, t in enumerate(cfg.layer_types) if t == "linear_attention"]
        self.qsa_layers = [i for i, t in enumerate(cfg.layer_types) if t != "linear_attention"]
        self.gdn_index = {layer: n for n, layer in enumerate(self.gdn_layers)}
        self.qsa_index = {layer: n for n, layer in enumerate(self.qsa_layers)}
        self.ple_layer = cfg.ple_layers[0] if cfg.ple_layers else None
        dev = self.device
        b, length = self.max_batch, self.max_len
        conv_dim = 2 * cfg.lin_k_heads * cfg.lin_k_dim + cfg.lin_v_heads * cfg.lin_v_dim
        self.conv_dim = conv_dim
        hc_dim = cfg.hc_count * cfg.hidden
        # Gated DeltaNet state ([slot, HV, V, K], SGLang layout) and the last conv inputs (oldest first).
        self.ssm = torch.zeros(
            (len(self.gdn_layers), b, cfg.lin_v_heads, cfg.lin_v_dim, cfg.lin_k_dim), dtype=torch.float32, device=dev
        )
        self.conv_hist = torch.zeros((len(self.gdn_layers), b, cfg.conv_kernel - 1, conv_dim), dtype=torch.bfloat16, device=dev)
        self.inter = torch.zeros(
            (len(self.gdn_layers), b, self.max_nodes, cfg.lin_v_heads, cfg.lin_v_dim, cfg.lin_k_dim),
            dtype=torch.float32,
            device=dev,
        )
        self.node_conv_in = torch.zeros((len(self.gdn_layers), b, self.max_nodes, conv_dim), dtype=torch.bfloat16, device=dev)
        # QSA caches: K/V rows are slot-major (row = slot * max_len + position) for the sparse kernel.
        kv_shape = (len(self.qsa_layers), b * length, cfg.num_kv_heads, cfg.head_dim)
        self.k_cache = torch.zeros(kv_shape, dtype=torch.bfloat16, device=dev)
        self.v_cache = torch.zeros(kv_shape, dtype=torch.bfloat16, device=dev)
        self.idx_keys = torch.zeros((len(self.qsa_layers), b, length, cfg.idx_head_dim), dtype=torch.bfloat16, device=dev)
        self.pooled = torch.zeros(
            (len(self.qsa_layers), b, length // cfg.idx_ratio + 8, cfg.idx_head_dim), dtype=torch.bfloat16, device=dev
        )
        self.req_to_token = (
            torch.arange(b, device=dev, dtype=torch.int32)[:, None] * length
            + torch.arange(length, device=dev, dtype=torch.int32)[None, :]
        ).contiguous()
        # PLE histories: raw last tokens (EOS-filled) and the last conv inputs (oldest first).
        self.ple_tokens = torch.full((b, cfg.ngram_size - 1), cfg.eos, dtype=torch.long, device=dev)
        self.ple_hist = torch.zeros((b, MAX_HISTORY, hc_dim), dtype=torch.bfloat16, device=dev)
        self.node_ple_in = torch.zeros((b, self.max_nodes, hc_dim), dtype=torch.bfloat16, device=dev)
        self.lengths = [0] * b
        # Distance-table column selections (device tensors: graph capture cannot index with Python lists).
        self._cols = {
            name: torch.tensor(cols, dtype=torch.long, device=dev)
            for name, cols in {
                "gdn_conv": [3, 2, 1, 0],
                "ple_conv": [9, 6, 3, 0],
                "gdn_hist": [2, 1, 0],
                "ple_hist": list(range(MAX_HISTORY - 1, -1, -1)),
                "tokens": [1, 0],
            }.items()
        }
        self.post: Optional[Callable] = None
        self._k_layernorm = torch.stack(
            [self.model.w[f"layers.{layer}.self_attn.indexer.k_layernorm.weight"] for layer in self.qsa_layers]
        )
        self.fused = None
        if fused:
            from qwen4.harness.fused import fuse_layer_weights

            self.fused = fuse_layer_weights(self.model)
        self._graphed = GraphCache(self._verify_core, enabled=use_graphs)
        self._mode = "dense"

    # -- bookkeeping -------------------------------------------------------------------------------------
    def reset(self, slot: int) -> None:
        cfg = self.cfg
        self.lengths[slot] = 0
        self.ssm[:, slot].zero_()
        self.conv_hist[:, slot].zero_()
        self.ple_tokens[slot].fill_(cfg.eos)
        self.ple_hist[slot].zero_()

    def advance(self, slot: int, count: int) -> None:
        self.lengths[slot] += count

    def logits(self, final_hidden: torch.Tensor) -> torch.Tensor:
        return self.target.true_logits(final_hidden)

    # -- shared layer pieces -------------------------------------------------------------------------------
    def _read(self, layer: int, stage: str, streams: torch.Tensor):
        cfg, model = self.cfg, self.model
        if self.fused is None:
            return model.gated_read(streams, f"layers.{layer}.{stage}")
        from qwen4.harness.fused import hc_read

        p = f"layers.{layer}.{stage}"
        return hc_read(
            streams, model.w[f"{p}.hc_norm.weight"], self.fused[layer][f"{stage}.down_inject"],
            model.w[f"{p}.input_mix_weight_up.weight"], cfg.hc_count, cfg.hidden, cfg.hc_lowrank, cfg.eps,
        )

    def _inject_read(self, layer: int, stage: str, streams, out, inject):
        from qwen4.harness.fused import hc_inject_read

        cfg, model = self.cfg, self.model
        p = f"layers.{layer}.{stage}"
        return hc_inject_read(
            streams, out, inject, model.w[f"{p}.hc_norm.weight"], self.fused[layer][f"{stage}.down_inject"],
            model.w[f"{p}.input_mix_weight_up.weight"], cfg.hc_count, cfg.hidden, cfg.hc_lowrank, cfg.eps,
        )

    @staticmethod
    def _combined_index(dist, columns, history_len: int):
        """Rows of ``cat(history [H rows, oldest first], node rows)`` at the distance-table ``columns``."""

        index = dist.index_select(-1, columns)
        return torch.where(index >= 0, history_len + index, history_len + index).clamp(min=0)

    def _inject(self, streams, out, inject):
        if self.fused is None:
            return self.model.inject(streams, out, inject)
        from qwen4.harness.fused import hc_inject

        return hc_inject(streams, out, inject)

    def _moe(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        model = self.model
        if self.fused is not None and self.moe_backend == "grouped":
            from qwen4.harness.fused import experts_grouped, moe_finish, moe_route

            cfg = self.cfg
            shape = x.shape
            flat = x.reshape(-1, shape[-1])
            weights, chosen, shared_act, shared_gate = moe_route(
                flat, self.fused[layer]["moe_in"], cfg.num_experts, cfg.top_k, cfg.shared_inter, cfg.norm_topk_prob
            )
            routed = experts_grouped(
                flat, weights, chosen, model.expert_w13[layer], model.expert_w2[layer], cfg.num_experts
            )
            out = moe_finish(routed, shared_act, shared_gate, model.w[f"layers.{layer}.mlp.shared_expert.down_proj.weight"])
            return out.view(shape)
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        weights, experts = model.route(layer, flat)
        if self.moe_backend == "fused":
            out = self._fused_experts(layer, flat, weights, experts)
        else:
            out = model.experts_grouped(layer, flat, weights, experts)
        return (out + model.shared_expert(layer, flat)).view(shape)

    def _fused_experts(self, layer, x, weights, experts):
        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts_impl

        return fused_experts_impl(
            x, self.model.expert_w13[layer], self.model.expert_w2[layer], weights.float(), experts.to(torch.int32)
        )

    # -- prefill -------------------------------------------------------------------------------------------
    @torch.no_grad()
    def prefill(self, slot: int, input_ids: torch.Tensor):
        """Append ``input_ids`` [T] to ``slot``. Returns ``(last final hidden [H], taps [T, C*H])``."""

        start = self.lengths[slot]
        total = start + int(input_ids.numel())
        if total + self.max_nodes > self.max_len:
            raise ValueError(f"sequence {total} (+{self.max_nodes} scratch) exceeds max_len {self.max_len}")
        aux_chunks, last_hidden = [], None
        # Prompt chunks have arbitrary lengths: the fused pieces (compiled once per shape for the verify graphs) run
        # eagerly here, or every new length recompiles them until dynamo's recompile limit fails the run.
        with torch.compiler.set_stance("force_eager"):
            for s0 in range(0, int(input_ids.numel()), self.prefill_chunk):
                ids = input_ids[s0 : s0 + self.prefill_chunk].to(self.device)
                final, aux = self._prefill_chunk(slot, start + s0, ids)
                aux_chunks.append(aux)
                last_hidden = final[-1]
                self.lengths[slot] = start + s0 + int(ids.numel())
        return last_hidden, torch.cat(aux_chunks, dim=0)

    def _prefill_chunk(self, slot: int, p0: int, ids: torch.Tensor):
        cfg, model = self.cfg, self.model
        count = int(ids.numel())
        p1 = p0 + count
        positions = torch.arange(p0, p1, device=self.device)
        x = F.embedding(ids, model.embed_weight)
        cos, sin = model.rope.cos_sin(positions, x.dtype)
        streams = x.repeat(1, cfg.hc_count)
        captured = {}
        for layer in range(cfg.num_layers):
            streams, mixed = self._prefill_layer(slot, layer, streams, ids, p0, p1, cos, sin)
            if layer in self.capture_set:
                captured[layer] = mixed
        final = model.gated_read(streams, "hyper_connection_mixer", combine=False)
        aux = torch.cat([captured[i] for i in self.capture], dim=-1)
        return final, aux

    def _prefill_layer(self, slot, layer, streams, ids, p0, p1, cos, sin):
        """One decoder layer over committed-to-be tokens ``[p0, p1)`` (updates the slot's state)."""

        model = self.model
        if layer == self.ple_layer:
            streams = streams + self._ple_prefill(slot, layer, streams, ids)
        mixed, inject = model.gated_read(streams, f"layers.{layer}.attn_hyper_connection")
        if layer in self.gdn_index:
            out = self._gdn_prefill(slot, layer, mixed)
        else:
            out = self._qsa_prefill(slot, layer, mixed, p0, p1, cos, sin)
        streams = model.inject(streams, out, inject)
        ffn, inject = model.gated_read(streams, f"layers.{layer}.mlp_hyper_connection")
        return model.inject(streams, self._moe(layer, ffn), inject), mixed

    def _ple_prefill(self, slot, layer, streams, ids):
        cfg, model = self.cfg, self.model
        hasher = model.ple_hashers[layer]
        ngram_ids = hasher.sequence_ids(ids, self.ple_tokens[slot])
        gated, normed = model.ple_values(layer, streams, ngram_ids)
        weight = model.w[f"layers.{layer}.ple.conv1d.weight"]
        x = torch.cat([self.ple_hist[slot], normed], dim=0).t().unsqueeze(0)  # [1, C, 9 + T]
        conv = F.silu(F.conv1d(x, weight, groups=weight.shape[0], dilation=cfg.ngram_size))[0].t()
        history = torch.cat([self.ple_tokens[slot], ids.long()])
        self.ple_tokens[slot] = history[-(cfg.ngram_size - 1) :]
        self.ple_hist[slot] = torch.cat([self.ple_hist[slot], normed], dim=0)[-MAX_HISTORY:]
        return gated + conv

    def _gdn_prefill(self, slot, layer, x):
        from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule

        cfg, model = self.cfg, self.model
        g_index = self.gdn_index[layer]
        count = x.shape[0]
        qkv, z, b, a = model.gdn_project(layer, x)
        weight = model.w[f"layers.{layer}.linear_attn.conv1d.weight"]
        window = torch.cat([self.conv_hist[g_index, slot], qkv], dim=0)
        conv = F.silu(F.conv1d(window.t().unsqueeze(0), weight, groups=weight.shape[0]))[0].t()
        self.conv_hist[g_index, slot] = window[-(cfg.conv_kernel - 1) :]
        q, k, v = model.gdn_split(conv)
        g, beta = model.gdn_gates(layer, b, a)
        cu = torch.tensor([0, count], dtype=torch.long, device=x.device)
        core = chunk_gated_delta_rule(
            q=q.unsqueeze(0).contiguous(),
            k=k.unsqueeze(0).contiguous(),
            v=v.unsqueeze(0).contiguous(),
            g=g.unsqueeze(0).contiguous(),
            beta=beta.unsqueeze(0).contiguous(),
            scale=cfg.lin_k_dim**-0.5,
            initial_state=self.ssm[g_index],
            initial_state_indices=torch.tensor([slot], dtype=torch.int32, device=x.device),
            cu_seqlens=cu,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
            inplace_update=True,
        )[0]
        z = z.unflatten(-1, (cfg.lin_v_heads, cfg.lin_v_dim))
        return model.gdn_output(layer, core[0], z)

    def _qsa_prefill(self, slot, layer, x, p0, p1, cos, sin):
        from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_decode_splitk_triton

        cfg, model = self.cfg, self.model
        q_index = self.qsa_index[layer]
        q, k, v, gate = model.qsa_project(layer, x, cos, sin)
        base = slot * self.max_len
        self.k_cache[q_index, base + p0 : base + p1] = k
        self.v_cache[q_index, base + p0 : base + p1] = v
        iq, raw = model.qsa_index_project(layer, x, cos, sin)
        self.idx_keys[q_index, slot, p0:p1] = raw
        ratio = cfg.idx_ratio
        first_block, end_block = p0 // ratio, p1 // ratio
        if end_block > first_block:
            groups = self.idx_keys[q_index, slot, first_block * ratio : end_block * ratio].view(-1, ratio, cfg.idx_head_dim)
            starts = torch.arange(first_block, end_block, device=x.device) * ratio
            self.pooled[q_index, slot, first_block:end_block] = model.qsa_block_keys(layer, groups, starts)
        positions = torch.arange(p0, p1, device=x.device)
        indices = self._prefill_indices(q_index, slot, iq, positions)
        rows = q.shape[0]
        out = sparse_gqa_decode_splitk_triton(
            q,
            self.k_cache[q_index],
            self.v_cache[q_index],
            self.req_to_token,
            torch.full((rows,), slot, dtype=torch.int32, device=x.device),
            indices,
            (positions + 1).to(torch.int32),
            cfg.head_dim**-0.5,
        )
        out = out.reshape(rows, -1) * torch.sigmoid(gate)
        return F.linear(out, model.w[f"layers.{layer}.self_attn.o_proj.weight"])

    def _prefill_indices(self, q_index, slot, iq, positions, chunk: int = 2048):
        """Per-query logical-position lists ``[T, 2051]`` (valid first) for queries at ``positions``."""

        cfg, model = self.cfg, self.model
        ratio = cfg.idx_ratio
        width = cfg.token_topk
        rows = positions.numel()
        out = torch.full((rows, width), -1, dtype=torch.int32, device=positions.device)
        last = int(positions[-1]) + 1
        num_blocks = last // ratio
        if num_blocks <= cfg.block_topk:
            # Every complete block is selected: the query sees its whole causal prefix.
            ar = torch.arange(width, device=positions.device)
            out = torch.where(ar[None, :] <= positions[:, None], ar[None, :], -1).to(torch.int32)
            return out
        keys = self.pooled[q_index, slot, :num_blocks]
        offsets = torch.arange(ratio, device=positions.device)
        tail_offsets = torch.arange(ratio - 1, device=positions.device)
        take = min(cfg.block_topk, num_blocks)
        block_ids = torch.arange(num_blocks, device=positions.device)
        for begin in range(0, rows, chunk):
            end = min(rows, begin + chunk)
            pos = positions[begin:end]
            complete = (pos + 1) // ratio
            scores = model.qsa_scores(iq[begin:end], keys)
            scores = scores.masked_fill(block_ids[None, :] >= complete[:, None], float("-inf"))
            values, blocks = scores.topk(take, dim=-1)
            tokens = (blocks[..., None] * ratio + offsets).flatten(-2)
            tokens = torch.where(torch.isfinite(values).repeat_interleave(ratio, dim=-1), tokens, -1)
            tail = (complete * ratio)[:, None] + tail_offsets
            tail = torch.where(tail <= pos[:, None], tail, -1)
            merged = torch.cat([tokens, tail], dim=-1)
            order = torch.argsort((merged < 0).to(torch.int8), dim=-1, stable=True)
            out[begin:end, : merged.shape[1]] = merged.gather(1, order).to(torch.int32)
        return out

    # -- verification ---------------------------------------------------------------------------------------
    @torch.no_grad()
    def verify(
        self,
        slots: Sequence[int],
        tokens: torch.Tensor,
        depths: torch.Tensor,
        ancestors: torch.Tensor,
        post_inputs: Sequence[torch.Tensor] = (),
    ) -> VerifyOutput:
        """Verify ``tokens``/``depths`` [B, N] (parents are ``post_inputs[1]``); see the module docstring."""

        nodes = tokens.shape[1]
        if nodes > self.max_nodes:
            raise ValueError(f"{nodes} nodes exceed max_nodes {self.max_nodes}")
        starts = [self.lengths[s] for s in slots]
        if max(starts) + nodes > self.max_len:
            raise ValueError("verify would exceed max_len")
        dense = max(starts) + self.max_depth + 1 <= self.cfg.token_topk
        self._mode = "dense" if dense else "sparse"
        meta = torch.tensor([list(slots), starts], dtype=torch.int64, pin_memory=True).to(self.device, non_blocking=True)
        parents = post_inputs[1]
        mode_flag = torch.zeros((1,) if dense else (2,), dtype=torch.int64, device=self.device)
        inputs = (tokens, depths, parents, meta, mode_flag, *post_inputs)
        outputs = self._graphed(*(t.contiguous() for t in inputs))
        return VerifyOutput(outputs[0], outputs[1], tuple(outputs[2:]))

    def _distance_tables(self, parents: torch.Tensor, depths: torch.Tensor):
        """``anc[b, i, k]`` = node index of the ancestor at distance ``k`` (0..MAX_HISTORY) of node ``i``, or
        ``-(k - depth)`` (1 = last committed token) when it lies in the committed history."""

        batch, nodes = parents.shape
        par = parents.clamp(min=0)
        columns = [torch.arange(nodes, device=parents.device)[None].expand(batch, -1)]
        current = columns[0]
        for k in range(1, MAX_HISTORY + 1):
            current = torch.where(current >= 0, par.gather(1, current.clamp(min=0)), current)
            committed = -(k - depths)
            current = torch.where(depths >= k, current, committed)
            columns.append(current)
        return torch.stack(columns, dim=-1)

    @staticmethod
    def _gather_history(node_rows: torch.Tensor, history: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        """Rows by distance-table entries: ``index >= 0`` -> ``node_rows[b, index]``; ``index = -j`` ->
        ``history[b, -j]`` (history is oldest-first, so ``-1`` is the last committed row)."""

        batch, nodes = index.shape[:2]
        flat = index.reshape(batch, -1)
        tree_part = node_rows.gather(1, flat.clamp(min=0)[..., None].expand(-1, -1, node_rows.shape[-1]))
        hist_index = (history.shape[1] + flat).clamp(min=0, max=history.shape[1] - 1)
        hist_part = history.gather(1, hist_index[..., None].expand(-1, -1, history.shape[-1]))
        out = torch.where((flat >= 0)[..., None], tree_part, hist_part)
        return out.view(batch, nodes, -1, node_rows.shape[-1])

    def _verify_core(self, tokens, depths, parents, meta, mode_flag, *post_inputs):
        cfg, model = self.cfg, self.model
        batch, nodes = tokens.shape
        slots, starts = meta[0], meta[1]
        dense = mode_flag.shape[0] == 1
        dist = self._distance_tables(parents, depths)  # [B, N, 10]
        positions = starts[:, None] + depths
        x = F.embedding(tokens, model.embed_weight)
        cos, sin = model.rope.cos_sin(positions.reshape(-1), x.dtype)
        streams = x.repeat(1, 1, cfg.hc_count)
        captured = {}
        qsa_ctx = self._qsa_context(slots, starts, depths, dist, dense)
        # Per-step row indices into cat(history, node rows) for the tree convolutions (oldest tap first).
        self._conv_index = self._combined_index(dist, self._cols["gdn_conv"], self.conv_hist.shape[2])
        self._ple_index = self._combined_index(dist, self._cols["ple_conv"], MAX_HISTORY)
        if dense:
            qsa_ctx["dense_indices"] = self._verify_indices(None, slots, starts, None, qsa_ctx, True)
        hook = getattr(self, "stream_hook", None)
        fuse = self.fused is not None and hook is None
        pending = None  # (out, inject) of the previous MoE, applied by the next read
        for layer in range(cfg.num_layers):
            if pending is not None and (not fuse or layer == self.ple_layer):
                streams = self._inject(streams, *pending)
                pending = None
            if hook is not None:
                hook(layer, streams)
            if layer == self.ple_layer:
                streams = streams + self._ple_verify(layer, slots, tokens, streams, dist)
            if pending is not None:
                streams, mixed, inject = self._inject_read(layer, "attn_hyper_connection", streams, *pending)
            else:
                mixed, inject = self._read(layer, "attn_hyper_connection", streams)
            if layer in self.capture_set:
                captured[layer] = mixed
            if layer in self.gdn_index:
                out = self._gdn_verify(layer, slots, mixed, parents, dist)
            else:
                out = self._qsa_verify(layer, slots, starts, mixed, cos, sin, qsa_ctx, dense)
            if fuse:
                streams, ffn, inject = self._inject_read(layer, "mlp_hyper_connection", streams, out, inject)
            else:
                streams = self._inject(streams, out, inject)
                ffn, inject = self._read(layer, "mlp_hyper_connection", streams)
            pending = (self._moe(layer, ffn), inject)
        streams = self._inject(streams, *pending)
        if hook is not None:
            hook(cfg.num_layers, streams)
        final = model.gated_read(streams, "hyper_connection_mixer", combine=False)
        aux = torch.cat([captured[i] for i in self.capture], dim=-1)
        # Read by commit_device (called from ``post`` inside the same graph).
        self._last_dist = dist
        self._commit_tokens = tokens
        extra = self.post(final, aux, slots, starts, *post_inputs) if self.post is not None else ()
        return (final, aux, *extra)

    def _ple_verify(self, layer, slots, tokens, streams, dist):
        cfg, model = self.cfg, self.model
        hasher = model.ple_hashers[layer]
        history_tokens = self.ple_tokens[slots]  # [B, 2] oldest first
        batch, nodes = tokens.shape

        def token_at(k):
            index = dist[..., k]
            tree = tokens.gather(1, index.clamp(min=0))
            hist = history_tokens.gather(1, (history_tokens.shape[1] + index).clamp(min=0, max=history_tokens.shape[1] - 1))
            return torch.where(index >= 0, tree, hist)

        prev1, prev2 = token_at(1), token_at(2)
        eos = cfg.eos
        shifted2 = torch.where(prev1 == eos, torch.full_like(prev2, eos), prev2)
        ids = hasher.ids_from_shifted([tokens.long(), prev1.long(), shifted2.long()])
        gated, normed = model.ple_values(layer, streams, ids)
        self.node_ple_in[slots, :nodes] = normed
        weight = model.w[f"layers.{layer}.ple.conv1d.weight"][:, 0, :]  # [C, 4]: taps at distances 9, 6, 3, 0
        rows = self._gather_history(normed, self.ple_hist[slots], dist.index_select(-1, self._cols["ple_conv"]))  # [B, N, 4, C]
        conv = F.silu((rows.float() * weight.t()[None, None].float()).sum(2)).to(normed.dtype)
        return gated + conv

    def _gdn_verify(self, layer, slots, x, parents, dist):
        from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
            fused_sigmoid_gating_delta_rule_update,
        )

        cfg, model = self.cfg, self.model
        g_index = self.gdn_index[layer]
        batch, nodes, _ = x.shape
        key_dim = cfg.lin_k_heads * cfg.lin_k_dim
        value_dim = cfg.lin_v_heads * cfg.lin_v_dim
        if self.fused is not None:
            from qwen4.harness.fused import gdn_in

            qkv, z, b, a = gdn_in(x, self.fused[layer]["gdn_in"], key_dim, value_dim, cfg.lin_v_heads)
        else:
            qkv, z, b, a = model.gdn_project(layer, x)
        self.node_conv_in[g_index, slots, :nodes] = qkv
        weight = model.w[f"layers.{layer}.linear_attn.conv1d.weight"][:, 0, :]  # [C, 4]: distances 3, 2, 1, 0
        if self.fused is not None:
            from qwen4.harness.fused import tree_conv_gather

            conv = tree_conv_gather(self.conv_hist[g_index, slots], qkv, self._conv_index, weight)
        else:
            rows = self._gather_history(qkv, self.conv_hist[g_index, slots], dist.index_select(-1, self._cols["gdn_conv"]))
            conv = F.silu((rows.float() * weight.t()[None, None].float()).sum(2)).to(qkv.dtype)
        key_dim = cfg.lin_k_heads * cfg.lin_k_dim
        q, k, v = torch.split(conv, [key_dim, key_dim, cfg.lin_v_heads * cfg.lin_v_dim], dim=-1)
        q = q.reshape(1, batch * nodes, cfg.lin_k_heads, cfg.lin_k_dim)
        k = k.reshape(1, batch * nodes, cfg.lin_k_heads, cfg.lin_k_dim)
        v = v.reshape(1, batch * nodes, cfg.lin_v_heads, cfg.lin_v_dim)
        cu = torch.arange(batch + 1, device=x.device, dtype=torch.int32) * nodes
        prefix = f"layers.{layer}.linear_attn"
        core = fused_sigmoid_gating_delta_rule_update(
            A_log=model.w[f"{prefix}.A_log"],
            a=a.reshape(1, batch * nodes, -1),
            dt_bias=model.w[f"{prefix}.dt_bias"],
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=q,
            k=k,
            v=v,
            b=b.reshape(1, batch * nodes, -1),
            initial_state_source=self.ssm[g_index],
            initial_state_indices=slots.to(torch.int32),
            scale=cfg.lin_k_dim**-0.5,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
            disable_state_update=True,
            intermediate_states_buffer=self.inter[g_index],
            intermediate_state_indices=slots.to(torch.int32),
            cache_steps=nodes,
            retrieve_parent_token=parents.to(torch.int32),
        )
        core = core.reshape(batch, nodes, cfg.lin_v_heads, cfg.lin_v_dim)
        z = z.reshape(batch, nodes, cfg.lin_v_heads, cfg.lin_v_dim)
        if self.fused is not None:
            from qwen4.harness.fused import gdn_out

            prefix = f"layers.{layer}.linear_attn"
            return gdn_out(core, z, model.w[f"{prefix}.norm.weight"], model.w[f"{prefix}.out_proj.weight"], cfg.eps, cfg.lin_v_dim)
        return model.gdn_output(layer, core, z)

    # -- QSA ---------------------------------------------------------------------------------------------
    def _qsa_context(self, slots, starts, depths, dist, dense: bool):
        """Per-node logical positions shared by all QSA layers.

        ``visible_tail [B, N, 3 + D + 1]``: the committed tail (positions ``4c..P-1``) followed by the node's path
        (root first, as storage positions ``P + node``), -1 padded; ``tail_len = r + d + 1``.
        """

        cfg = self.cfg
        ratio = cfg.idx_ratio
        batch, nodes = depths.shape
        device = depths.device
        c = starts // ratio
        r = starts - c * ratio
        width = (ratio - 1) + self.max_depth + 1
        j = torch.arange(width, device=device)
        # Entries after the committed tail are path positions k = j - r (k = 0 is the root).
        path_k = j[None, None, :] - r[:, None, None]
        path_nodes = self._path_nodes(dist, depths)  # [B, N, D+1] node at path position k
        node_at = path_nodes.gather(2, path_k.clamp(min=0, max=path_nodes.shape[2] - 1).expand(batch, nodes, -1))
        committed_pos = (c * ratio)[:, None, None] + j[None, None, :]
        path_pos = starts[:, None, None] + node_at
        in_tail = j[None, None, :] < r[:, None, None]
        valid = j[None, None, :] < (r[:, None, None] + depths[..., None] + 1)
        visible = torch.where(in_tail, committed_pos, path_pos)
        visible = torch.where(valid, visible, -1)
        return {"visible_tail": visible, "tail_len": r[:, None] + depths + 1, "c": c, "r": r}

    def _path_nodes(self, dist, depths):
        """``[B, N, max_depth + 1]``: node index at path position ``k`` (0 = root) of every node."""

        batch, nodes = depths.shape
        device = depths.device
        # Full ancestor chains: extend the distance table by walking parents (depths <= max_depth).
        par_tab = dist[..., 1]  # parent (or negative = committed for the root)
        chain = [torch.arange(nodes, device=device)[None].expand(batch, -1)]
        current = chain[0]
        for _ in range(self.max_depth):
            parent = par_tab.gather(1, current.clamp(min=0))
            current = torch.where(current > 0, parent, current)
            chain.append(current)
        chain = torch.stack(chain, dim=-1)  # [B, N, D+1]: chain[..., k] = ancestor at distance k
        k = torch.arange(self.max_depth + 1, device=device)
        distance = (depths[..., None] - k).clamp(min=0)
        return chain.gather(2, distance)

    def _qsa_verify(self, layer, slots, starts, x, cos, sin, ctx, dense: bool):
        from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_decode_splitk_triton

        cfg, model = self.cfg, self.model
        q_index = self.qsa_index[layer]
        batch, nodes, _ = x.shape
        flat = x.reshape(batch * nodes, -1)
        if self.fused is not None:
            from qwen4.harness.fused import qsa_in

            prefix = f"layers.{layer}.self_attn"
            q, k, v, gate, iq, raw = qsa_in(
                flat, self.fused[layer]["qsa_in"], model.w[f"{prefix}.q_norm.weight"], model.w[f"{prefix}.k_norm.weight"],
                model.w[f"{prefix}.indexer.q_layernorm.weight"], cos, sin, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
                cfg.idx_heads, cfg.idx_head_dim, cfg.eps,
            )
        else:
            q, k, v, gate = model.qsa_project(layer, flat, cos, sin)
            iq, raw = model.qsa_index_project(layer, flat, cos, sin)
        rows = (slots[:, None] * self.max_len + starts[:, None] + torch.arange(nodes, device=x.device)).reshape(-1)
        self.k_cache[q_index, rows] = k
        self.v_cache[q_index, rows] = v
        storage = (starts[:, None] + torch.arange(nodes, device=x.device)).reshape(-1)
        self.idx_keys[q_index, slots.repeat_interleave(nodes), storage] = raw
        if dense and "dense_indices" in ctx:
            indices = ctx["dense_indices"]
        else:
            indices = self._verify_indices(q_index, slots, starts, iq.view(batch, nodes, *iq.shape[1:]), ctx, dense)
        out = sparse_gqa_decode_splitk_triton(
            q,
            self.k_cache[q_index],
            self.v_cache[q_index],
            self.req_to_token,
            slots.repeat_interleave(nodes).to(torch.int32),
            indices.reshape(batch * nodes, -1),
            (starts[:, None] + nodes).expand(-1, nodes).reshape(-1).to(torch.int32),
            cfg.head_dim**-0.5,
        )
        if self.fused is not None:
            from qwen4.harness.fused import qsa_out

            return qsa_out(out, gate, model.w[f"layers.{layer}.self_attn.o_proj.weight"]).view(batch, nodes, -1)
        out = out.reshape(batch * nodes, -1) * torch.sigmoid(gate)
        return F.linear(out, model.w[f"layers.{layer}.self_attn.o_proj.weight"]).view(batch, nodes, -1)

    def _verify_indices(self, q_index, slots, starts, iq, ctx, dense: bool):
        cfg, model = self.cfg, self.model
        ratio = cfg.idx_ratio
        width = cfg.token_topk
        visible, tail_len, c, r = ctx["visible_tail"], ctx["tail_len"], ctx["c"], ctx["r"]
        device = visible.device
        batch, nodes = visible.shape[:2]
        ar = torch.arange(width, device=device)
        if dense:
            # All complete blocks selected: committed prefix [0, 4c) then the visible tail sequence.
            committed = (c * ratio)[:, None, None]
            tail_index = (ar[None, None, :] - committed).clamp(min=0, max=visible.shape[-1] - 1)
            from_tail = visible.gather(2, tail_index.expand(batch, nodes, -1))
            out = torch.where(ar[None, None, :] < committed, ar[None, None, :].expand(batch, nodes, -1), from_tail)
            limit = committed + tail_len[..., None]
            return torch.where(ar[None, None, :] < limit, out, -1).to(torch.int32)
        # Sparse: score committed blocks (shared) and the node's mixed blocks; take the top 512.
        num_cache_blocks = self.pooled.shape[2]
        keys = self.pooled[q_index, slots]  # [B, NB, D]
        scores = torch.einsum("bnhd,bkd->bnkh", iq.float(), keys.float())
        scores = torch.relu(scores).sum(-1) / (cfg.idx_head_dim**0.5)
        block_ids = torch.arange(num_cache_blocks, device=device)
        scores = scores.masked_fill(block_ids[None, None, :] >= c[:, None, None], float("-inf"))
        # Mixed blocks from the visible tail sequence (committed tail + path), up to 5 per node.
        max_mixed = visible.shape[-1] // ratio
        groups = visible[..., : max_mixed * ratio].reshape(batch, nodes, max_mixed, ratio)
        group_ok = (torch.arange(max_mixed, device=device)[None, None, :] + 1) * ratio <= tail_len[..., None]
        raw = self.idx_keys[q_index, slots[:, None, None, None].expand_as(groups), groups.clamp(min=0)]
        mixed_starts = ((c * ratio)[:, None, None] + torch.arange(max_mixed, device=device) * ratio).expand(batch, nodes, -1)
        mixed_keys = model.qsa_block_keys(
            self.qsa_layers[q_index], raw.reshape(-1, ratio, cfg.idx_head_dim), mixed_starts.reshape(-1)
        ).view(batch, nodes, max_mixed, -1)
        mixed_scores = torch.relu(torch.einsum("bnhd,bnkd->bnkh", iq.float(), mixed_keys.float())).sum(-1)
        mixed_scores = (mixed_scores / (cfg.idx_head_dim**0.5)).masked_fill(~group_ok, float("-inf"))
        all_scores = torch.cat([scores, mixed_scores], dim=-1)
        values, chosen = all_scores.topk(cfg.block_topk, dim=-1)
        offsets = torch.arange(ratio, device=device)
        is_mixed = chosen >= num_cache_blocks
        committed_tokens = chosen[..., None] * ratio + offsets
        mixed_index = (chosen - num_cache_blocks).clamp(min=0, max=max_mixed - 1)
        mixed_tokens = groups.gather(2, mixed_index[..., None].expand(-1, -1, -1, ratio))
        tokens = torch.where(is_mixed[..., None], mixed_tokens, committed_tokens).flatten(-2)
        tokens = torch.where(torch.isfinite(values).repeat_interleave(ratio, dim=-1), tokens, -1)
        # Tail: the last tail_len % 4 entries of the visible tail sequence.
        tail_start = (tail_len // ratio) * ratio
        t = torch.arange(ratio - 1, device=device)
        tail_index = (tail_start[..., None] + t).clamp(max=visible.shape[-1] - 1)
        tail = visible.gather(2, tail_index)
        tail = torch.where(tail_start[..., None] + t < tail_len[..., None], tail, -1)
        merged = torch.cat([tokens, tail], dim=-1)
        order = torch.argsort((merged < 0).to(torch.int8), dim=-1, stable=True)
        return merged.gather(2, order)[..., :width].to(torch.int32)

    # -- commit -------------------------------------------------------------------------------------------
    def commit_device(self, slots, starts, path_nodes, path_valid) -> None:
        """Keep the accepted path (``path_nodes`` [B, M], root first, padded with 0 / ``path_valid``)."""

        cfg, model = self.cfg, self.model
        batch, count = path_nodes.shape
        device = path_nodes.device
        accepted = path_valid.sum(1)  # M_b >= 1
        last = path_nodes.gather(1, (accepted - 1)[:, None])[:, 0]  # last accepted node
        dist = self._last_dist  # [B, N, 10]
        last_dist = dist.gather(1, last[:, None, None].expand(-1, 1, dist.shape[-1]))[:, 0]  # [B, 10]
        # GDN states and conv histories (rows at distances 2, 1, 0 from the last node, oldest first).
        self.ssm[:, slots] = self.inter[:, slots, last]
        conv_index = self._combined_index(last_dist[:, None, :], self._cols["gdn_hist"], self.conv_hist.shape[2])[:, 0]
        source = torch.cat([self.conv_hist[:, slots], self.node_conv_in[:, slots]], dim=2)  # [G, B, 3 + N, C]
        rows = source.gather(2, conv_index[None, :, :, None].expand(source.shape[0], -1, -1, source.shape[-1]))
        self.conv_hist[:, slots] = rows
        # PLE: last tokens and conv inputs (distances 8..0).
        ple_index = last_dist.index_select(1, self._cols["ple_hist"])[:, None, :]
        rows = self._gather_history(self.node_ple_in[slots], self.ple_hist[slots], ple_index)
        self.ple_hist[slots] = rows[:, 0]
        tokens = self._commit_tokens
        hist_tokens = self.ple_tokens[slots]
        tok_index = last_dist.index_select(1, self._cols["tokens"])
        tree_tok = tokens.gather(1, tok_index.clamp(min=0))
        old_tok = hist_tokens.gather(1, (hist_tokens.shape[1] + tok_index).clamp(min=0, max=hist_tokens.shape[1] - 1))
        self.ple_tokens[slots] = torch.where(tok_index >= 0, tree_tok, old_tok)
        # QSA: move accepted K/V and indexer keys from P + node to P + m.
        offsets = torch.arange(count, device=device)
        dst = starts[:, None] + offsets
        src = torch.where(path_valid, starts[:, None] + path_nodes, dst)
        flat_dst = (slots[:, None] * self.max_len + dst).reshape(-1)
        flat_src = (slots[:, None] * self.max_len + src).reshape(-1)
        self.k_cache[:, flat_dst] = self.k_cache[:, flat_src]
        self.v_cache[:, flat_dst] = self.v_cache[:, flat_src]
        rows_b = slots[:, None].expand_as(dst)
        self.idx_keys[:, rows_b, dst] = self.idx_keys[:, rows_b, src]
        # Pooled keys of the blocks that may have completed: [c, c + 5) (rewritten until complete).
        ratio = cfg.idx_ratio
        first = starts // ratio
        blocks = first[:, None] + torch.arange(5, device=device)
        token_pos = (blocks[..., None] * ratio + torch.arange(ratio, device=device)).clamp(max=self.max_len - 1)
        raw = self.idx_keys[:, slots[:, None, None].expand_as(token_pos), token_pos]  # [Q, B, 5, 4, D]
        pooled = raw.float().mean(dim=3).to(raw.dtype)
        normed = rms_norm_1p(pooled, self._k_layernorm[:, None, None, :], cfg.eps)
        cos, sin = model.rope.cos_sin((blocks * ratio).reshape(-1), normed.dtype)
        keys = Rope.apply(normed.reshape(-1, 1, normed.shape[-1]), cos.repeat(len(self.qsa_layers), 1),
                          sin.repeat(len(self.qsa_layers), 1)).view_as(normed)
        self.pooled[:, slots[:, None].expand_as(blocks), blocks.clamp(max=self.pooled.shape[2] - 1)] = keys
