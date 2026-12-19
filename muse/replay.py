"""Offline sequential-replay acceptance-length evaluation for DFlash-family drafters on Muse.

For a realized target sequence ``y`` (prompt followed by a response that the target sampled), the draft
proposal at anchor ``t`` depends only on the committed prefix ``y[:t+1]``. Matching-based verification
then accepts the longest prefix of ``y[t+1:]`` that the proposal contains, so ``a(t)`` can be computed
for every anchor from one teacher-forced target pass. Decoding is simulated by walking
``t -> t + a(t) + 1`` from the first response token, which reproduces the per-round acceptance length
(AL, bonus token included) of real speculative decoding on the same continuation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import torch

from muse.sampling import sparse_target_probs
from muse.tree import build_pruned_trees, chain_accept_lengths, tree_accept_lengths


@dataclass
class ReplayMethod:
    """A proposal rule evaluated at every anchor.

    ``kind`` is ``"chain"`` (one path) or ``"tree"`` (pruned tree with ``budget``/``width``).
    ``lattice`` maps ``(runner, hidden [A, D, H], anchor_tokens [A])`` to either the chain tokens
    ``[A, D]`` or ``(edge_log_probs [A, D, K, K], candidate_ids [A, D, K])``.
    """

    name: str
    kind: str
    lattice: Callable
    budget: int = 0
    width: int = 0
    depth_bonus: float = 0.0
    block: Optional[int] = None


@dataclass
class SequenceReplay:
    accept: dict[str, torch.Tensor] = field(default_factory=dict)
    response_start: int = 0
    length: int = 0


def draft_attention_mask(
    relative_anchors: torch.Tensor,
    ctx_len: int,
    block: int,
    window: Optional[int],
    *,
    block_causal: bool,
) -> torch.Tensor:
    """Dense [1, 1, A*block, ctx_len + A*block] allow-mask for parallel draft blocks.

    Context keys precede each block's anchor; with a window, query offset ``j`` sees context keys at
    absolute positions ``>= anchor + j - (window - 1)`` (SpecForge's sliding contract). Block keys
    belong to the query's own block, optionally causal within the block.
    """

    device = relative_anchors.device
    num = relative_anchors.numel()
    q = torch.arange(num * block, device=device)
    q_block, q_off = q // block, q % block
    anchor = relative_anchors.reshape(-1)[q_block][:, None]
    kv = torch.arange(ctx_len + num * block, device=device)[None, :]
    context = (kv < ctx_len) & (kv < anchor)
    if window:
        context &= kv >= anchor + q_off[:, None] - (window - 1)
    kv_block, kv_off = (kv - ctx_len) // block, (kv - ctx_len) % block
    drafts = (kv >= ctx_len) & (kv_block == q_block[:, None])
    if block_causal:
        drafts &= kv_off <= q_off[:, None]
    return (context | drafts)[None, None]


def set_inference_block_size(draft, block: int) -> None:
    """Run a DFlash-family draft on ``block``-token blocks (SGLang's ``set_block_size``)."""

    from specforge.modeling.draft.dflash2 import DFlashGroupedConv

    for module in draft.modules():
        if isinstance(module, DFlashGroupedConv):
            module.block_size = int(block)


class DraftRunner:
    """Runs a DFlash-family draft over many anchors of one teacher-forced sequence.

    ``block_size`` overrides the checkpoint's block (DFlash-2 served with 7 draft tokens uses 8),
    mirroring SGLang's ``draft_model.set_block_size``: the same weights run on shorter blocks, with
    DFlash-2's grouped convolutions applied per shorter block.
    """

    def __init__(
        self,
        draft,
        target,
        *,
        anchor_chunk: int = 256,
        block_causal: Optional[bool] = None,
        block_size: Optional[int] = None,
    ) -> None:
        self.draft = draft
        self.target = target
        self.block = int(block_size or draft.block_size)
        if not 2 <= self.block <= int(draft.block_size):
            raise ValueError(f"inference block size {self.block} outside [2, {draft.block_size}]")
        self.mask_token_id = int(draft.mask_token_id)
        self.window = draft.sliding_window
        self.layer_types = tuple(getattr(draft, "layer_types", ("full_attention",)))
        self.anchor_chunk = int(anchor_chunk)
        # The official Muse DFlash-2 is served (SGLang) with bidirectional attention inside the block even
        # on sliding-window layers; replay reproduces SGLang's greedy AL only under that contract.
        self.block_causal = False if block_causal is None else bool(block_causal)

    @torch.no_grad()
    def block_hidden(
        self, input_ids: torch.Tensor, aux: torch.Tensor, anchors: torch.Tensor
    ) -> torch.Tensor:
        """Final draft hidden states at block offsets 1..block-1 for sorted ``anchors``: [A, block-1, H]."""

        device = aux.device
        num = int(anchors.numel())
        a_min, a_max = int(anchors[0]), int(anchors[-1])
        ctx_start = max(0, a_min - (self.window - 1)) if self.window else 0
        ctx_end = a_max
        context = aux[ctx_start:ctx_end].unsqueeze(0)
        ctx_len = ctx_end - ctx_start
        noise = torch.full((num, self.block), self.mask_token_id, dtype=torch.long, device=device)
        noise[:, 0] = input_ids[anchors]
        noise_embedding = self.target.raw_embed(noise).reshape(1, num * self.block, -1)
        offsets = torch.arange(self.block, device=device)
        position_ids = torch.cat(
            [
                torch.arange(ctx_start, ctx_end, device=device),
                (anchors[:, None] + offsets).reshape(-1),
            ]
        ).unsqueeze(0)
        relative = anchors - ctx_start
        masks = {}
        for layer_type in set(self.layer_types):
            sliding = layer_type == "sliding_attention"
            masks[layer_type] = draft_attention_mask(
                relative,
                ctx_len,
                self.block,
                self.window if sliding else None,
                block_causal=self.block_causal and sliding,
            )
        set_inference_block_size(self.draft, self.block)
        hidden = self.draft(
            position_ids=position_ids,
            noise_embedding=noise_embedding,
            target_hidden=context,
            attention_mask=masks,
        )
        return hidden.reshape(num, self.block, -1)[:, 1:].contiguous()

    @torch.no_grad()
    def replay_sequence(
        self,
        input_ids: torch.Tensor,
        aux: torch.Tensor,
        response_start: int,
        methods: Sequence[ReplayMethod],
        *,
        final_hidden: Optional[torch.Tensor] = None,
        sampling: Optional["SamplingSpec"] = None,
    ) -> SequenceReplay:
        """Compute ``a(t)`` for every anchor ``t`` in ``[response_start, L-2]`` and every method.

        ``chain_stochastic`` methods instead return, per anchor, the probability of accepting each
        depth along the realized path; they need the target's final hidden states and sampling spec.
        """

        length = int(input_ids.numel())
        depth = self.block - 1
        device = aux.device
        anchors_all = torch.arange(response_start, length - 1, device=device)
        result = SequenceReplay(response_start=response_start, length=length)
        per_method = {m.name: [] for m in methods}
        padded = torch.cat(
            [input_ids, torch.full((depth,), -1, dtype=input_ids.dtype, device=device)]
        )
        offsets = torch.arange(depth, device=device)
        for start in range(0, int(anchors_all.numel()), self.anchor_chunk):
            anchors = anchors_all[start : start + self.anchor_chunk]
            hidden = self.block_hidden(input_ids, aux, anchors)
            anchor_tokens = input_ids[anchors]
            continuation = padded[anchors[:, None] + 1 + offsets]
            cache: dict = {"continuation": continuation}
            if final_hidden is not None and sampling is not None:
                positions = (anchors[:, None] + offsets).clamp(max=length - 2)
                cache["target_probs"] = sampling.sparse_probs(
                    self.target.true_logits(final_hidden[positions])
                )
            for method in methods:
                if method.kind == "chain":
                    chain = method.lattice(self, hidden, anchor_tokens, cache)
                    accepted = chain_accept_lengths(chain, continuation)
                elif method.kind == "chain_stochastic":
                    accepted = method.lattice(self, hidden, anchor_tokens, cache)
                    accepted = accepted.masked_fill(continuation < 0, 0.0).float()
                else:
                    edges, candidates = method.lattice(self, hidden, anchor_tokens, cache)
                    tree = build_pruned_trees(
                        edges,
                        candidates,
                        budget=method.budget,
                        width=method.width,
                        depth_bonus=method.depth_bonus,
                    )
                    accepted = tree_accept_lengths(tree, continuation)
                per_method[method.name].append(accepted)
        for name, chunks in per_method.items():
            result.accept[name] = torch.cat(chunks).cpu()
        return result


@dataclass(frozen=True)
class SamplingSpec:
    """Target sampling policy (temperature, then joint top-k/top-p), as SGLang applies it."""

    temperature: float
    top_k: int
    top_p: float

    def sparse_probs(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(ids, probs)`` over the top-k support of ``logits`` [..., V]."""

        return sparse_target_probs(logits, self.temperature, self.top_k, self.top_p)


def sequential_walk_stochastic(
    accept_probs: torch.Tensor,
    response_start: int,
    length: int,
    *,
    walks: int = 16,
    seed: int = 0,
) -> tuple[int, int]:
    """Monte-Carlo decoding walk when depth ``j`` is accepted with probability ``accept_probs[t, j]``.

    Acceptance stops at the first rejected depth, so ``P(a >= k) = prod_{j<=k} accept_probs[t, j]``.
    """

    survival = accept_probs.double().cumprod(dim=-1).numpy()
    generator = torch.Generator().manual_seed(seed)
    uniforms = torch.rand((walks, length), generator=generator, dtype=torch.float64).numpy()
    tokens = rounds = 0
    for walk in range(walks):
        position = response_start
        while position < length - 1:
            row = survival[position - response_start]
            a = int((row > uniforms[walk, position]).sum())
            position += min(a, length - 1 - position) + 1
            rounds += 1
        tokens += length - 1 - response_start
    return tokens, rounds


def sequential_walk(accept: torch.Tensor, response_start: int, length: int) -> tuple[int, int]:
    """Simulate decoding from the first response token. Returns ``(generated_tokens, rounds)``.

    ``accept[i]`` is ``a(response_start + i)``. Prefill emits the first response token; each round
    then commits ``a + 1`` tokens (accepted drafts plus the target's bonus token).
    """

    position, rounds = response_start, 0
    values = accept.tolist()
    while position < length - 1:
        a = min(int(values[position - response_start]), length - 1 - position)
        position += a + 1
        rounds += 1
    return length - 1 - response_start, rounds


# ---------------------------------------------------------------------------------------------------
# Lattice builders. ``cache`` is shared by all methods within one anchor chunk.


def _unary_topk(runner: DraftRunner, hidden: torch.Tensor, k: int, cache: dict):
    key = ("unary_topk", k)
    if key not in cache:
        logits = runner.target.raw_logits(hidden)
        values, ids = logits.topk(k, dim=-1)
        cache[key] = (values.float(), ids)
    return cache[key]


def unary_chain(runner: DraftRunner, hidden, anchor_tokens, cache):
    _, ids = _unary_topk(runner, hidden, 1, cache)
    return ids[..., 0]


def dflash2_chain(runner: DraftRunner, hidden, anchor_tokens, cache):
    selector = runner.draft.candidate_selector
    values, ids = _unary_topk(runner, hidden, selector.top_k, cache)
    return selector.greedy_path(
        candidate_ids=ids,
        unary_logits=values,
        hidden_states=hidden,
        anchor_token_ids=anchor_tokens,
    )


def _sparse_lookup(ids: torch.Tensor, sparse) -> torch.Tensor:
    """Probability of every id in ``ids`` [..., K] under a sparse ``(ids, probs)`` [..., S] distribution."""

    sparse_ids, sparse_probs = sparse
    match = ids[..., :, None] == sparse_ids[..., None, :]
    return (match.float() * sparse_probs[..., None, :]).sum(dim=-1)


def dflash2_chain_stochastic(temperature: float = 1.0):
    """SGLang's sampled DFlash-2 path: draft ~ softmax((u + delta) / T) over the selector top-k,
    token-level rejection sampling. Returns per-depth acceptance probability ``sum_x min(p, q)`` along
    the realized path (the predecessor of depth ``j`` is the realized token)."""

    def build(runner: DraftRunner, hidden, anchor_tokens, cache):
        selector = runner.draft.candidate_selector
        values, ids = _unary_topk(runner, hidden, selector.top_k, cache)
        continuation = cache["continuation"]
        predecessor = torch.cat([anchor_tokens[:, None], continuation[:, :-1]], dim=1).clamp(min=0)
        context = selector.predecessor_codebook[predecessor] * selector.hidden_projection(hidden)
        correction = torch.einsum(
            "adr,adkr->adk", context.float(), selector.successor_codebook[ids].float()
        )
        q = torch.softmax((values + correction) / temperature, dim=-1)
        p = _sparse_lookup(ids, cache["target_probs"])
        return torch.minimum(p, q).sum(dim=-1)

    return build


def dflash2_lattice(k: Optional[int] = None):
    """DFlash-2's own selector scores (u + delta) normalized over the top-k successors."""

    def build(runner: DraftRunner, hidden, anchor_tokens, cache):
        selector = runner.draft.candidate_selector
        top_k = int(k or selector.top_k)
        values, ids = _unary_topk(runner, hidden, top_k, cache)
        predecessor = torch.cat(
            [anchor_tokens[:, None, None].expand(-1, 1, top_k), ids[:, :-1]], dim=1
        )
        context = selector.predecessor_codebook[predecessor] * selector.hidden_projection(
            hidden
        )[:, :, None]
        correction = torch.einsum(
            "adpr,adcr->adpc", context.float(), selector.successor_codebook[ids].float()
        )
        scores = values[:, :, None, :] + correction
        return torch.log_softmax(scores, dim=-1), ids

    return build


def unary_lattice(k: int):
    """Position-independent unary scores (DDTree-style) over the top-k candidates."""

    def build(runner: DraftRunner, hidden, anchor_tokens, cache):
        values, ids = _unary_topk(runner, hidden, k, cache)
        log_probs = torch.log_softmax(values, dim=-1)[:, :, None, :].expand(-1, -1, k, -1)
        return log_probs, ids

    return build


def ubtree_lattice(k: Optional[int] = None):
    """UBTree selector edge log-probabilities over the proposer's top-k candidates."""

    def build(runner: DraftRunner, hidden, anchor_tokens, cache):
        selector = runner.draft.bigram_selector
        if not selector.tied_token_factorizer.cache_ready:
            selector.materialize_factor_cache(runner.target.embed_weight)
        top_k = int(k or selector.candidate_k)
        values, ids = _unary_topk(runner, hidden, top_k, cache)
        depth = hidden.shape[1]
        predecessor_ids = torch.cat(
            [anchor_tokens[:, None, None].expand(-1, 1, top_k), ids[:, :-1]], dim=1
        )
        gate = selector.project_hidden(hidden)
        states = selector.predecessor_factors(predecessor_ids) * gate[:, :, None, :]
        successors = selector.successor_factors(ids)
        correction = torch.einsum("adpr,adkr->adpk", states.float(), successors.float())
        alpha, lam = selector.depth_conditioner.scales(dtype=torch.float32, device=hidden.device)
        logits = (
            alpha[:depth, None, None] * values[:, :, None, :]
            + lam[:depth, None, None] * correction
        )
        return torch.log_softmax(logits, dim=-1), ids

    return build


def summarize(accepts: dict[str, list[tuple[int, int]]]) -> dict[str, dict]:
    """Aggregate ``(generated_tokens, rounds)`` pairs into token-weighted AL per method."""

    summary = {}
    for name, pairs in accepts.items():
        tokens = sum(t for t, _ in pairs)
        rounds = sum(r for _, r in pairs)
        per_seq = [t / r for t, r in pairs if r]
        summary[name] = {
            "al": tokens / rounds if rounds else math.nan,
            "mean_seq_al": sum(per_seq) / len(per_seq) if per_seq else math.nan,
            "tokens": tokens,
            "rounds": rounds,
            "sequences": len(pairs),
        }
    return summary
