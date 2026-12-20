"""Draft proposals and lossless verification walks.

Everything runs on the GPU inside the captured graphs: proposals (and their sampling) with the draft
block forward, the walk with verification, which returns one packed (on_path, bonus, tokens) tensor.

Greedy (T=0): the target's argmax is matched against the children of the current node.

Sampled (T>0), exact with respect to the target's sampling distribution ``p`` (top-k/top-p filtered):

* DFlash-2 chain (SGLang's sampled path): each draft token ``x_j ~ q_j`` along the selector lattice;
  accept with ``min(1, p(x)/q(x))``, otherwise emit a token from ``norm(max(0, p - q))``.
* UBTree hybrid tree: a node's deterministic children are point-mass proposals (sample ``y ~ p``; the child
  equal to ``y`` is accepted), followed by at most one child sampled from the selector's tail
  ``q_tail = q(. | not a deterministic sibling)``, tested against ``p_res = p(. | not a deterministic
  sibling)`` by rejection sampling. Leaves emit ``y ~ p``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from muse.sampling import sparse_target_probs
from muse.tree import build_pruned_trees

STOP_TOKENS = (200008, 200001)


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_k: int = 20
    top_p: float = 0.95

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0


def sparse_probs(logits: torch.Tensor, sampling: SamplingParams):
    """The target's top-k / top-p filtered distribution: ids/probs [..., k] (GPU tensors)."""

    return sparse_target_probs(logits, sampling.temperature, sampling.top_k, sampling.top_p)


# ---------------------------------------------------------------------------------------------------
# Tree flattening (GPU, static shapes)


def chain_structure(batch: int, depth: int, device):
    nodes = depth + 1
    depths = torch.arange(nodes, device=device).expand(batch, -1).contiguous()
    parents = (torch.arange(nodes, device=device) - 1).expand(batch, -1).contiguous()
    ancestors = torch.ones((nodes, nodes), dtype=torch.bool, device=device).tril()
    return depths, parents, ancestors.expand(batch, -1, -1).contiguous()


def flatten_tree(tree, anchor_tokens: torch.Tensor, budget: int):
    """Depth-major node order (root = 0). Returns tokens, depths, parents, ancestors [B, N, N], valid and
    the candidate column of every node at its depth (-1 for the root and padding)."""

    batch, depth, width = tree.selected.shape
    device = anchor_tokens.device
    nodes = budget + 1
    selected = tree.selected.reshape(batch, depth * width)
    rank = torch.cumsum(selected.long(), dim=1)  # 1-based node index among selected entries
    node_index = torch.where(selected, rank, torch.zeros_like(rank)).clamp(max=nodes - 1)
    target_index = torch.where(selected, node_index, torch.full_like(node_index, nodes))
    flat_depth = torch.arange(depth, device=device).repeat_interleave(width)[None].expand(batch, -1)
    by_slot = node_index.reshape(batch, depth, width)
    parent_node = torch.zeros_like(node_index)
    parent_node[:, width:] = by_slot[:, :-1].gather(2, tree.parent_slot[:, 1:]).reshape(batch, -1)

    def scatter(values, fill):
        out = torch.full((batch, nodes + 1), fill, dtype=values.dtype, device=device)
        out.scatter_(1, target_index, values)
        return out[:, :nodes]

    valid = scatter(selected, False)
    valid[:, 0] = True
    tokens = scatter(tree.tokens.reshape(batch, -1), 0)
    tokens[:, 0] = anchor_tokens
    tokens = torch.where(valid, tokens, anchor_tokens[:, None].expand(-1, nodes))
    depths = scatter(flat_depth + 1, 1)
    depths[:, 0] = 0
    parents = scatter(parent_node, 0)
    parents[:, 0] = -1
    cand = scatter(tree.cand_index.reshape(batch, -1), -1)
    cand[:, 0] = -1
    eye = torch.eye(nodes, dtype=torch.bool, device=device)[None].expand(batch, -1, -1)
    has_parent = (parents >= 0)[:, :, None]
    parent_rows = parents.clamp(min=0)[:, :, None].expand(-1, -1, nodes)
    ancestors = eye.clone()
    for _ in range(depth):
        ancestors = eye | (ancestors.gather(1, parent_rows) & has_parent)
    return tokens, depths, parents, ancestors, valid, cand


def greedy_walk(tokens, parents, valid, argmax, depth_limit: int = 16):
    """Accepted-path mask [B, N] and bonus token [B] for greedy matching (depth-major node order)."""

    nodes = tokens.shape[1]
    parent = parents.clamp(min=0)
    match = (tokens == argmax.gather(1, parent)) & valid & (parents >= 0)
    on_path = torch.zeros_like(match)
    on_path[:, 0] = True
    for _ in range(min(nodes - 1, depth_limit)):
        on_path = on_path | (match & on_path.gather(1, parent))
    index = torch.arange(nodes, device=tokens.device)[None]
    last = torch.where(on_path, index, torch.zeros_like(index)).amax(1)
    return on_path, argmax.gather(1, last[:, None])[:, 0]


# ---------------------------------------------------------------------------------------------------
# Lattices (GPU)


def dflash2_lattice(draft, target, hidden, anchor_tokens):
    selector = draft.candidate_selector
    unary = target.raw_logits(hidden).float()
    values, ids = unary.topk(selector.top_k, dim=-1)
    scores = selector.build_lattice(
        candidate_ids=ids, unary_logits=values, hidden_states=hidden, anchor_token_ids=anchor_tokens
    )
    return ids, values, scores.float()


def _depth_scales(selector, depth: int, device):
    """Per-depth (alpha, lambda) for ``depth`` draft positions; depths past the trained block (inference with
    a larger block than training) reuse the last trained scales."""

    alpha, lam = selector.depth_conditioner.scales(dtype=torch.float32, device=device)
    if depth > alpha.shape[0]:
        pad = depth - alpha.shape[0]
        alpha = torch.cat([alpha, alpha[-1:].expand(pad)])
        lam = torch.cat([lam, lam[-1:].expand(pad)])
    return alpha[:depth], lam[:depth]


def ubtree_lattice(draft, target, hidden, anchor_tokens, candidate_k: int):
    """UBTree edge log-probabilities [B, D, K, K] and candidate ids [B, D, K]."""

    selector = draft.bigram_selector
    unary = target.raw_logits(hidden).float()
    values, ids = unary.topk(candidate_k, dim=-1)
    depth = hidden.shape[1]
    predecessor_ids = torch.cat([anchor_tokens[:, None, None].expand(-1, 1, candidate_k), ids[:, :-1]], dim=1)
    gate = selector.project_hidden(hidden).float()
    states = selector.predecessor_factors(predecessor_ids).float() * gate[:, :, None, :]
    correction = torch.einsum("adpr,adkr->adpk", states, selector.successor_factors(ids).float())
    alpha, lam = _depth_scales(selector, depth, hidden.device)
    logits = alpha[:, None, None] * values[:, :, None, :] + lam[:, None, None] * correction
    return torch.log_softmax(logits, dim=-1), ids


def _compiled(fn, enabled: bool):
    """``torch.compile`` a post-processing closure (fuses its many small kernels; traced once per shape
    during graph warm-up, before capture)."""

    if not enabled:
        return fn
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    return torch.compile(fn, fullgraph=True, dynamic=False)


def make_draft_post(method, draft, target, sampling: SamplingParams, compile: bool = False):
    """Proposal head captured with the draft block forward. Returns ``tokens`` (+ ``depths, parents,
    ancestors, valid`` for trees) and, when sampling, the sampled tree layout."""

    if method.name == "dflash2":
        if sampling.greedy:

            def post(hidden, anchor_tokens):
                ids, values, _ = dflash2_lattice(draft, target, hidden, anchor_tokens)
                path = draft.candidate_selector.greedy_path(
                    candidate_ids=ids, unary_logits=values, hidden_states=hidden, anchor_token_ids=anchor_tokens
                )
                return (torch.cat([anchor_tokens[:, None], path], dim=1),)

            return _compiled(post, compile)

        def post(hidden, anchor_tokens):
            ids, _, scores = dflash2_lattice(draft, target, hidden, anchor_tokens)
            uniforms = torch.rand(ids.shape[:2], device=ids.device)
            return dflash2_sampled_chain(ids, scores, sampling.temperature, anchor_tokens, uniforms)

        return _compiled(post, compile)
    if method.name == "ubtree":
        selector = draft.bigram_selector
        if not selector.tied_token_factorizer.cache_ready:
            selector.materialize_factor_cache(target.embed_weight)

        def post(hidden, anchor_tokens):
            edges, ids = ubtree_lattice(draft, target, hidden, anchor_tokens, method.candidate_k)
            tree = build_pruned_trees(edges, ids, budget=method.budget, width=method.width)
            tokens, depths, parents, ancestors, valid, _ = flatten_tree(tree, anchor_tokens, method.budget)
            if sampling.greedy:
                return tokens, depths, parents, ancestors, valid
            if method.tail_temperature <= 0:
                # Deterministic tree (tail temperature 0): every child is a point mass, so the walk samples the
                # target and follows the matching child.
                batch, nodes = tokens.shape
                none = torch.zeros((batch, nodes), dtype=torch.bool, device=tokens.device)
                tail = torch.zeros((batch, nodes, ids.shape[2]), dtype=torch.float32, device=tokens.device)
                return tokens, depths, parents, ancestors, valid, none, tail[..., 0], tail.long(), tail
            uniforms = torch.rand(tokens.shape, device=tokens.device)
            layout = hybrid_assign(
                parents, depths, valid, edges, ids, anchor_tokens, uniforms, ids.shape[1], method.tail_temperature
            )
            return (layout[0], depths, parents, ancestors, valid, *layout[1:])

        return _compiled(post, compile)
    return None


def make_walk(target, sampling: SamplingParams, max_depth: int = 15, compile: bool = False):
    """Walk captured with verification: ``walk(final, *post_inputs) -> (on_path [B, N], bonus [B])``."""

    if sampling.greedy:

        def walk(final, tokens, parents, valid):
            argmax = target.true_logits(final).argmax(-1)
            return greedy_walk(tokens, parents, valid, argmax, depth_limit=min(tokens.shape[1] - 1, max_depth))

        return _compiled(walk, compile)

    def walk(final, tokens, parents, valid, sampled, q_sampled, tail_ids, tail_q):
        p_ids, p_probs = sparse_probs(target.true_logits(final), sampling)
        uniforms = torch.rand((*tokens.shape, 3), device=tokens.device)
        iterations = min(tokens.shape[1] - 1, max_depth)
        return sampled_walk(
            p_ids, p_probs, tokens, parents, valid, sampled, q_sampled, tail_ids, tail_q, uniforms, iterations
        )

    return _compiled(walk, compile)


def path_from_mask(on_path: torch.Tensor, max_path: int):
    """Accepted node indices [B, M] (root first, increasing; padded with 0) and their validity mask."""

    nodes = on_path.shape[1]
    max_path = min(max_path, nodes)
    index = torch.arange(nodes, device=on_path.device)
    order = torch.where(on_path, index, index + nodes).argsort(dim=1)[:, :max_path]
    valid = torch.arange(max_path, device=on_path.device)[None] < on_path.sum(1, keepdim=True)
    return torch.where(valid, order, torch.zeros_like(order)), valid


# ---------------------------------------------------------------------------------------------------
# Sampled mode (GPU, static shapes; captured with the draft block / verification graphs)
#
# Sampled tree layout shared by all methods: ``sampled[c]`` marks the child drawn from its parent's tail
# distribution; other children are deterministic (point-mass) proposals. ``q_sampled[c]`` is the tail
# probability of the sampled child's token, and ``tail_ids``/``tail_q`` [B, N, K] hold each parent's tail
# distribution over its candidate successors (zero on deterministic successors).


def sample_sparse(ids: torch.Tensor, probs: torch.Tensor, uniforms: torch.Tensor) -> torch.Tensor:
    """Inverse-CDF draw from unnormalized sparse distributions ``ids``/``probs`` [..., k]."""

    cdf = probs.cumsum(-1)
    index = (cdf < uniforms[..., None] * cdf[..., -1:]).sum(-1, keepdim=True).clamp(max=ids.shape[-1] - 1)
    return ids.gather(-1, index)[..., 0]


def dflash2_sampled_chain(ids, scores, temperature: float, anchor_tokens, uniforms):
    """SGLang's sampled DFlash-2 path: ``x_d ~ softmax(scores[d, x_{d-1}] / T)`` along the selector lattice.
    Returns the sampled tree layout for the chain (every draft node is a sampled child)."""

    batch, depth, k = ids.shape
    arange = torch.arange(batch, device=ids.device)
    rows = torch.zeros(batch, dtype=torch.long, device=ids.device)
    tokens, q_sampled, tail_q = [anchor_tokens], [torch.zeros_like(uniforms[:, 0])], []
    for d in range(depth):
        q = torch.softmax(scores[arange, d, rows].float() / temperature, dim=-1)
        choice = (q.cumsum(-1) < uniforms[:, d : d + 1]).sum(-1).clamp(max=k - 1)
        tokens.append(ids[arange, d, choice])
        q_sampled.append(q.gather(1, choice[:, None])[:, 0])
        tail_q.append(q)
        rows = choice
    tail_q.append(torch.zeros_like(tail_q[-1]))
    sampled = torch.ones((batch, depth + 1), dtype=torch.bool, device=ids.device)
    sampled[:, 0] = False
    tail_ids = torch.cat([ids, torch.zeros_like(ids[:, :1])], dim=1)
    return torch.stack(tokens, 1), sampled, torch.stack(q_sampled, 1), tail_ids, torch.stack(tail_q, 1)


def hybrid_assign(
    parents, depths, valid, edges, ids, anchor_tokens, uniforms, iterations: int, tail_temperature: float = 1.0
):
    """T>0 UBTree proposal on the pruned skeleton. A node with ``n`` children (node-index order) gives its
    first ``n - 1`` children the top successors under ``q(. | node token)`` and samples the last one from
    the tail ``q`` restricted to the remaining successors. ``tail_temperature`` sharpens (< 1) the
    proposal distribution; the walk stays exact because it tests against the ``q`` actually sampled from.
    Returns tokens and the sampled tree layout."""

    batch, nodes = parents.shape
    depth, k = ids.shape[1], ids.shape[2]
    device = parents.device
    sorted_q, ranking = torch.softmax(edges.float() / tail_temperature, dim=-1).sort(dim=-1, descending=True)
    flat_rank = ranking.reshape(batch, depth * k, k)
    flat_sorted = sorted_q.reshape(batch, depth * k, k)
    flat_cdf = sorted_q.cumsum(-1).reshape(batch, depth * k, k)
    child = valid & (parents >= 0)
    par = parents.clamp(min=0)
    earlier = torch.ones((nodes, nodes), dtype=torch.bool, device=device).tril(-1)
    ordinal = ((par[:, :, None] == par[:, None, :]) & child[:, None, :] & earlier).sum(-1)
    count = torch.zeros((batch, nodes), dtype=torch.long, device=device).scatter_add_(1, par, child.long())
    siblings = count.gather(1, par)
    sampled = child & (ordinal == siblings - 1)
    level = depths.gather(1, par).clamp(max=depth - 1)
    u = uniforms.gather(1, par)

    def rows_of(table, index):
        return table.gather(1, index[..., None].expand(-1, -1, k))

    def tail_offset(cdf, n):
        return torch.where(n >= 2, cdf.gather(2, (n - 2).clamp(min=0)[..., None])[..., 0], torch.zeros_like(cdf[..., 0]))

    rows = torch.zeros((batch, nodes), dtype=torch.long, device=device)
    for _ in range(iterations):
        flat = level * k + rows.gather(1, par)
        rank, cdf = rows_of(flat_rank, flat), rows_of(flat_cdf, flat)
        offset = tail_offset(cdf, siblings)
        position = (cdf < (offset + u * (1 - offset))[..., None]).sum(-1)
        position = torch.where(sampled, torch.maximum(position, siblings - 1), ordinal).clamp(max=k - 1)
        rows = torch.where(child, rank.gather(2, position[..., None])[..., 0], torch.zeros_like(rows))
    q_sampled = torch.where(
        sampled, rows_of(flat_sorted, flat).gather(2, position[..., None])[..., 0] / (1 - offset).clamp(min=1e-30), 0.0
    )
    tokens = ids.reshape(batch, depth * k).gather(1, level * k + rows)
    tokens = torch.where(child, tokens, anchor_tokens[:, None].expand(-1, nodes))

    own = depths.clamp(max=depth - 1) * k + rows  # each node as a parent
    rank, ordered = rows_of(flat_rank, own), rows_of(flat_sorted, own)
    offset = tail_offset(rows_of(flat_cdf, own), count)
    keep = (torch.arange(k, device=device)[None, None] >= (count - 1)[..., None]) & (count > 0)[..., None]
    tail_q = torch.where(keep, ordered / (1 - offset).clamp(min=1e-30)[..., None], 0.0)
    tail_ids = rows_of(ids, depths.clamp(max=depth - 1)).gather(2, rank)
    return tokens, sampled, q_sampled, tail_ids, tail_q


def sampled_walk(p_ids, p_probs, tokens, parents, valid, sampled, q_sampled, tail_ids, tail_q, uniforms, iterations):
    """Lossless walk for the sampled tree layout against the target's sparse ``p`` [B, N, k].

    Every node decides independently: draw ``y ~ p`` and accept the deterministic child equal to ``y``;
    otherwise test the sampled child against ``p_res = p`` restricted to non-deterministic tokens with
    ``min(1, p_res / q_tail)``. The path follows accepted children from the root; its last node emits
    ``norm(max(0, p_res - q_tail))`` after a rejected sampled child, else ``y``. Returns on_path [B, N] and
    the bonus token [B]."""

    batch, nodes, top = p_ids.shape
    probs = p_probs.float()
    child = valid & (parents >= 0)
    par = parents.clamp(min=0)
    index = torch.arange(nodes, device=p_ids.device)
    y = sample_sparse(p_ids, probs, uniforms[..., 0])
    p_of_child = (
        probs.gather(1, par[..., None].expand(-1, -1, top))
        * (p_ids.gather(1, par[..., None].expand(-1, -1, top)) == tokens[..., None])
    ).sum(-1)
    det = child & ~sampled
    zeros = torch.zeros_like(probs[..., 0])
    det_mass = zeros.scatter_add(1, par, torch.where(det, p_of_child, 0.0))
    hit = det & (tokens == y.gather(1, par))
    hit_any = zeros.scatter_add(1, par, hit.float()) > 0
    has_sampled = zeros.scatter_add(1, par, (child & sampled).float()) > 0
    remaining = (1.0 - det_mass).clamp(min=0.0)
    p_res_child = p_of_child / remaining.gather(1, par).clamp(min=1e-30)
    ratio = p_res_child / q_sampled.float().clamp(min=1e-30)
    accept = hit | (child & sampled & ~hit_any.gather(1, par) & (uniforms[..., 1].gather(1, par) < ratio))
    on_path = index[None].expand(batch, -1) == 0
    for _ in range(iterations):
        on_path = on_path | (accept & on_path.gather(1, par))
    last = torch.where(on_path, index[None], 0).amax(1)

    det_child_of = det[:, None, :] & (par[:, None, :] == index[None, :, None])  # [B, parent, child]
    det_token = ((p_ids[..., None] == tokens[:, None, None, :]) & det_child_of[:, :, None, :]).any(-1)
    p_res = torch.where(det_token, 0.0, probs) / remaining[..., None].clamp(min=1e-30)
    q_at = ((p_ids[..., None] == tail_ids[:, :, None, :]) * tail_q[:, :, None, :].float()).sum(-1)
    residual = (p_res - q_at).clamp(min=0.0)
    rejected = has_sampled & ~hit_any & (residual.sum(-1) > 0)
    bonus = torch.where(rejected, sample_sparse(p_ids, residual, uniforms[..., 2]), y)
    return on_path, bonus.gather(1, last[:, None])[:, 0]


def expected_accept(p_ids, p_probs, tokens, parents, valid, sampled, q_sampled, iterations, return_reach=False):
    """E[accepted draft tokens] of :func:`sampled_walk` for a realized proposal, in closed form over the
    walk's randomness: deterministic child ``v`` of ``u`` is accepted w.p. ``p_u(t_v)``, the sampled child
    w.p. ``(1 - p_u(det)) * min(1, p_res(x) / q_tail(x))``; sums reach probabilities over the tree [B]
    (``return_reach`` also returns the per-node reach probabilities [B, N])."""

    batch, nodes, top = p_ids.shape
    probs = p_probs.float()
    child = valid & (parents >= 0)
    par = parents.clamp(min=0)
    p_of_child = (
        probs.gather(1, par[..., None].expand(-1, -1, top))
        * (p_ids.gather(1, par[..., None].expand(-1, -1, top)) == tokens[..., None])
    ).sum(-1)
    det = child & ~sampled
    det_mass = torch.zeros_like(p_of_child).scatter_add(1, par, torch.where(det, p_of_child, 0.0))
    remaining = (1.0 - det_mass).clamp(min=0.0).gather(1, par)
    accept_sampled = remaining * torch.clamp(
        p_of_child / remaining.clamp(min=1e-30) / q_sampled.float().clamp(min=1e-30), max=1.0
    )
    accept = torch.where(det, p_of_child, torch.where(child & sampled, accept_sampled, 0.0))
    reach = (torch.arange(nodes, device=p_ids.device) == 0).float()[None].expand(batch, -1)
    for _ in range(iterations):
        reach = torch.where(child, accept * reach.gather(1, par), reach)
    expected = (reach * child).sum(1)
    return (expected, reach) if return_reach else expected
