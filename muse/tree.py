"""Batched GPU DARTree-style pruned tree search over a candidate lattice.

Matches ``specforge.inference.ubtree.tree.build_bigram_tree_cpu(builder="pruned")``:
depth-wise expansion keeps the top-``width`` extensions across the whole frontier, then a global
top-``budget`` over the union of retained nodes picks the verification tree (root excluded).
Path scores are cumulative edge log-probabilities, so a child never outscores its parent; ties
prefer shallower nodes, which keeps the selection prefix closed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

# Strictly orders a parent ahead of a child whose edge log-prob rounds to 0 in fp32.
_DEPTH_TIE_BREAK = 1e-6


@dataclass
class TreeBatch:
    """Retained supertree for ``A`` lattices with ``D`` depths and frontier ``W``.

    ``scores``/``cand_index``/``parent_slot``/``valid``/``selected`` are ``[A, D, W]``.
    ``parent_slot[:, d]`` indexes the frontier of depth ``d - 1`` (unused at depth 0).
    ``tokens`` holds the token id of every retained node.
    """

    scores: torch.Tensor
    cand_index: torch.Tensor
    parent_slot: torch.Tensor
    valid: torch.Tensor
    selected: torch.Tensor
    tokens: torch.Tensor

    @property
    def num_nodes(self) -> torch.Tensor:
        return self.selected.sum(dim=(1, 2))


def build_pruned_trees(
    edge_log_probs: torch.Tensor,
    candidate_ids: torch.Tensor,
    *,
    budget: int,
    width: int,
    depth_bonus: float = 0.0,
    candidate_valid: Optional[torch.Tensor] = None,
) -> TreeBatch:
    """Build pruned trees for a batch of lattices.

    ``edge_log_probs`` is ``[A, D, K, K]`` (row = predecessor candidate index; only row 0 is used at
    depth 0, whose predecessor is the anchor). ``candidate_ids`` is ``[A, D, K]``.
    """

    if edge_log_probs.ndim != 4 or candidate_ids.ndim != 3:
        raise ValueError("expected edge_log_probs [A,D,K,K] and candidate_ids [A,D,K]")
    if depth_bonus > 0:
        raise ValueError("depth_bonus must be non-positive")
    num, depth, k, _ = edge_log_probs.shape
    width = min(int(width), k)
    device = edge_log_probs.device
    edges = edge_log_probs.float()
    if candidate_valid is not None:
        edges = edges.masked_fill(~candidate_valid[:, :, None, :], float("-inf"))

    scores = torch.full((num, depth, width), float("-inf"), device=device)
    cand_index = torch.zeros((num, depth, width), dtype=torch.long, device=device)
    parent_slot = torch.zeros((num, depth, width), dtype=torch.long, device=device)

    first = edges[:, 0, 0, :]
    top_scores, top_index = first.topk(width, dim=-1)
    scores[:, 0] = top_scores
    cand_index[:, 0] = top_index
    for d in range(1, depth):
        rows = edges[:, d].gather(1, cand_index[:, d - 1, :, None].expand(-1, -1, k))
        total = scores[:, d - 1, :, None] + rows
        top_scores, flat_index = total.reshape(num, width * k).topk(width, dim=-1)
        scores[:, d] = top_scores
        parent_slot[:, d] = flat_index // k
        cand_index[:, d] = flat_index % k

    valid = torch.isfinite(scores)
    depths = torch.arange(1, depth + 1, device=device, dtype=torch.float32)
    key = scores + (depth_bonus - _DEPTH_TIE_BREAK) * depths[None, :, None]
    key = key.masked_fill(~valid, float("-inf")).reshape(num, depth * width)
    take = min(int(budget), depth * width)
    chosen = key.topk(take, dim=-1).indices
    selected = torch.zeros((num, depth * width), dtype=torch.bool, device=device)
    selected.scatter_(1, chosen, True)
    selected = selected.reshape(num, depth, width) & valid
    tokens = candidate_ids.gather(2, cand_index)
    return TreeBatch(scores, cand_index, parent_slot, valid, selected, tokens)


def tree_accept_lengths(tree: TreeBatch, continuation: torch.Tensor) -> torch.Tensor:
    """Number of draft tokens accepted when the target emits ``continuation`` ([A, D], -1 = unknown).

    Matching-based verification follows the unique child whose token equals the target sample, so the
    accepted count is the depth of the deepest selected node on the continuation's path.
    """

    num, depth, width = tree.tokens.shape
    matched = (tree.tokens[:, 0] == continuation[:, :1]) & tree.selected[:, 0]
    accepted = matched.any(dim=-1).long()
    for d in range(1, depth):
        parent_matched = matched.gather(1, tree.parent_slot[:, d])
        matched = (
            parent_matched
            & (tree.tokens[:, d] == continuation[:, d : d + 1])
            & tree.selected[:, d]
        )
        accepted += matched.any(dim=-1).long()
    return accepted


def chain_accept_lengths(chain: torch.Tensor, continuation: torch.Tensor) -> torch.Tensor:
    """Accepted count for a single draft path ``chain`` ([A, D])."""

    return (chain == continuation).long().cumprod(dim=-1).sum(dim=-1)
