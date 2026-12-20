"""Statistical losslessness of the GPU sampled walks (UBTree hybrid tree, DFlash-2 sampled chain)."""

import pytest
import torch

from muse.harness.speculative import dflash2_sampled_chain, flatten_tree, hybrid_assign, sampled_walk
from muse.tree import build_pruned_trees

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

VOCAB, TOP, K, DEPTH, SAMPLES = 40, 12, 16, 4, 200_000


def _markov_target(gen):
    ids = torch.stack([torch.randperm(VOCAB, generator=gen)[:TOP] for _ in range(VOCAB)])
    probs = torch.distributions.Dirichlet(torch.full((TOP,), 0.7)).sample((VOCAB,))
    return ids.cuda(), probs.cuda()


def _lattice(gen, p_ids_table, p_probs_table, anchor):
    """Candidates = top marginal tokens per depth; edges = noisy log target transitions."""

    dense = torch.zeros(VOCAB, VOCAB, device="cuda")
    dense.scatter_(1, p_ids_table, p_probs_table)
    marginal = torch.zeros(VOCAB, device="cuda")
    marginal[anchor] = 1.0
    prev = torch.tensor([anchor], device="cuda")
    ids, edges = [], []
    for _ in range(DEPTH):
        marginal = marginal @ dense
        cand = (marginal + 1e-6 * torch.rand(VOCAB, generator=gen).cuda()).topk(K).indices
        noise = 0.5 * torch.randn(len(prev), K, generator=gen).cuda()
        rows = torch.log(dense[prev][:, cand] + 1e-3) + noise
        edges.append(torch.log_softmax(rows.expand(K, K) if len(prev) == 1 else rows, dim=-1))
        ids.append(cand)
        prev = cand
    return torch.stack(edges)[None], torch.stack(ids)[None]


def _emitted(tokens, on_path, bonus):
    """First two emitted tokens (second = -1 when the step emitted one token)."""

    depth_one = on_path[:, 1:].float().argmax(1) + 1
    has_child = on_path[:, 1:].any(1)
    first = torch.where(has_child, tokens.gather(1, depth_one[:, None])[:, 0], bonus)
    second_node = torch.where(on_path, torch.arange(on_path.shape[1], device=on_path.device), 0)
    # node right after depth_one on the path (if any), else the bonus
    later = on_path & (torch.arange(on_path.shape[1], device=on_path.device)[None] > depth_one[:, None])
    nxt = torch.where(later, second_node, on_path.shape[1]).amin(1)
    second = torch.where(nxt < on_path.shape[1], tokens.gather(1, nxt.clamp(max=on_path.shape[1] - 1)[:, None])[:, 0], bonus)
    return first, torch.where(has_child, second, torch.full_like(second, -1))


def _tv(samples, ids, probs):
    counts = torch.bincount(samples, minlength=VOCAB).float()
    expected = torch.zeros(VOCAB, device=samples.device).index_add_(0, ids, probs)
    return 0.5 * (counts / counts.sum() - expected).abs().sum().item()


def _check(tokens, on_path, bonus, anchor, p_ids_table, p_probs_table):
    first, second = _emitted(tokens, on_path, bonus)
    assert _tv(first, p_ids_table[anchor], p_probs_table[anchor]) < 0.01
    checked = 0
    for t1 in torch.unique(first[second >= 0]).tolist():
        rows = (first == t1) & (second >= 0)
        if rows.sum() < 10_000:
            continue
        assert _tv(second[rows], p_ids_table[t1], p_probs_table[t1]) < 0.02, t1
        checked += 1
    assert checked >= 2


def _walk(tokens, parents, valid, layout, p_ids_table, p_probs_table, iterations):
    p_ids, p_probs = p_ids_table[tokens], p_probs_table[tokens]
    uniforms = torch.rand((*tokens.shape, 3), device=tokens.device)
    return sampled_walk(p_ids, p_probs, tokens, parents, valid, *layout, uniforms, iterations)


@pytest.mark.parametrize("tail_temperature", [1.0, 0.5])
def test_hybrid_tree_walk_is_lossless(tail_temperature):
    gen = torch.Generator().manual_seed(1)
    torch.manual_seed(1)
    p_ids_table, p_probs_table = _markov_target(gen)
    anchor = 7
    edges, ids = _lattice(gen, p_ids_table, p_probs_table, anchor)
    tree = build_pruned_trees(edges, ids, budget=12, width=4)
    anchors = torch.full((SAMPLES,), anchor, device="cuda")
    skeleton = flatten_tree(tree, anchors[:1], 12)
    tokens, depths, parents, _, valid, _ = (t.expand(SAMPLES, *t.shape[1:]).contiguous() for t in skeleton)
    assert valid.sum(1)[0] == 13 and (parents[0] >= 0).sum() == 12
    edges_b, ids_b = edges.expand(SAMPLES, -1, -1, -1), ids.expand(SAMPLES, -1, -1)
    uniforms = torch.rand(tokens.shape, device="cuda")
    tokens, *layout = hybrid_assign(parents, depths, valid, edges_b, ids_b, anchors, uniforms, DEPTH, tail_temperature)
    on_path, bonus = _walk(tokens, parents, valid, layout, p_ids_table, p_probs_table, DEPTH)
    assert on_path[:, 1:].any(1).float().mean() > 0.3
    _check(tokens, on_path, bonus, anchor, p_ids_table, p_probs_table)


def test_dflash2_chain_walk_is_lossless():
    gen = torch.Generator().manual_seed(2)
    torch.manual_seed(2)
    p_ids_table, p_probs_table = _markov_target(gen)
    anchor = 3
    scores, ids = _lattice(gen, p_ids_table, p_probs_table, anchor)
    anchors = torch.full((SAMPLES,), anchor, device="cuda")
    uniforms = torch.rand((SAMPLES, DEPTH), device="cuda")
    tokens, *layout = dflash2_sampled_chain(
        ids.expand(SAMPLES, -1, -1), scores.expand(SAMPLES, -1, -1, -1), 1.0, anchors, uniforms
    )
    nodes = DEPTH + 1
    parents = (torch.arange(nodes, device="cuda") - 1).expand(SAMPLES, -1)
    valid = torch.ones_like(tokens, dtype=torch.bool)
    on_path, bonus = _walk(tokens, parents, valid, layout, p_ids_table, p_probs_table, DEPTH)
    assert on_path[:, 1:].any(1).float().mean() > 0.3
    _check(tokens, on_path, bonus, anchor, p_ids_table, p_probs_table)


def test_expected_accept_matches_monte_carlo():
    from muse.harness.speculative import expected_accept

    gen = torch.Generator().manual_seed(3)
    torch.manual_seed(3)
    p_ids_table, p_probs_table = _markov_target(gen)
    anchor = 11
    edges, ids = _lattice(gen, p_ids_table, p_probs_table, anchor)
    tree = build_pruned_trees(edges, ids, budget=12, width=4)
    skeleton = flatten_tree(tree, torch.tensor([anchor], device="cuda"), 12)
    _, depths, parents, _, valid, _ = skeleton
    uniforms = torch.rand(depths.shape, device="cuda")
    tokens, *layout = hybrid_assign(
        parents, depths, valid, edges, ids, torch.tensor([anchor], device="cuda"), uniforms, DEPTH, 0.7
    )
    # One realized proposal, many walks: the closed form must match the Monte Carlo mean path length.
    expand = lambda t: t.expand(SAMPLES, *t.shape[1:]).contiguous()
    tokens_b, parents_b, valid_b = expand(tokens), expand(parents), expand(valid)
    layout_b = [expand(t) for t in layout]
    on_path, _ = _walk(tokens_b, parents_b, valid_b, layout_b, p_ids_table, p_probs_table, DEPTH)
    monte_carlo = (on_path.sum(1) - 1).float().mean().item()
    p_ids, p_probs = p_ids_table[tokens], p_probs_table[tokens]
    closed = expected_accept(p_ids, p_probs, tokens, parents, valid, layout[0], layout[1], DEPTH).item()
    assert abs(closed - monte_carlo) < 0.01 + 0.01 * closed, (closed, monte_carlo)
