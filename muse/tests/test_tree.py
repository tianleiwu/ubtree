import pytest
import torch

from muse.tree import build_pruned_trees, chain_accept_lengths, tree_accept_lengths
from specforge.inference.ubtree.tree import build_bigram_tree_cpu


def _random_lattices(num, depth, k, vocab, seed):
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(num, depth, k, k, generator=generator) * 2.0
    edges = torch.log_softmax(logits, dim=-1)
    candidates = torch.stack(
        [torch.randperm(vocab, generator=generator)[:k] for _ in range(num * depth)]
    ).reshape(num, depth, k)
    return edges, candidates


def _cpu_paths(edges, candidates, budget, width):
    tree = build_bigram_tree_cpu(
        anchor_token=torch.tensor([7]),
        candidate_ids=candidates,
        edge_log_probs=edges,
        budget=budget,
        builder="pruned",
        supertree_width=width,
    )
    paths = set()
    for node in range(1, len(tree.token_values)):
        path, cursor = [], node
        while cursor > 0:
            path.append(tree.token_values[cursor])
            cursor = tree.parents[cursor]
        paths.add(tuple(reversed(path)))
    return tree, paths


def _gpu_paths(tree, index):
    selected = tree.selected[index]
    depth, width = selected.shape
    paths = {}
    for d in range(depth):
        for w in range(width):
            if not tree.valid[index, d, w]:
                continue
            token = int(tree.tokens[index, d, w])
            prefix = () if d == 0 else paths[(d - 1, int(tree.parent_slot[index, d, w]))]
            paths[(d, w)] = prefix + (token,)
    return {paths[(d, w)] for d in range(depth) for w in range(width) if selected[d, w]}


@pytest.mark.parametrize("budget,width", [(15, 8), (31, 12), (63, 12), (8, 4)])
def test_gpu_builder_matches_cpu_reference(budget, width):
    edges, candidates = _random_lattices(6, 15, 16, 1000, seed=budget * 31 + width)
    gpu = build_pruned_trees(edges, candidates, budget=budget, width=width)
    for index in range(edges.shape[0]):
        _, cpu_paths = _cpu_paths(edges[index], candidates[index], budget, width)
        assert _gpu_paths(gpu, index) == cpu_paths


def test_tree_accept_matches_cpu_walk():
    edges, candidates = _random_lattices(16, 15, 16, 50, seed=3)
    gpu = build_pruned_trees(edges, candidates, budget=31, width=12)
    for index in range(edges.shape[0]):
        cpu_tree, _ = _cpu_paths(edges[index], candidates[index], 31, 12)
        # Follow the highest-scoring child at each step, then diverge to a random token.
        generator = torch.Generator().manual_seed(index)
        continuation, node = [], 0
        stop = int(torch.randint(0, 16, (1,), generator=generator))
        for depth in range(15):
            children = cpu_tree.child_maps[node]
            if depth < stop and children:
                token, node = next(iter(children.items()))
            else:
                token = int(torch.randint(0, 50, (1,), generator=generator))
            continuation.append(token)
        expected, node = 0, 0
        for token in continuation:
            child = cpu_tree.child_maps[node].get(token)
            if child is None:
                break
            node, expected = child, expected + 1
        got = tree_accept_lengths(
            build_pruned_trees(
                edges[index : index + 1], candidates[index : index + 1], budget=31, width=12
            ),
            torch.tensor([continuation]),
        )
        assert int(got[0]) == expected
    assert gpu.num_nodes.max() <= 31


def test_chain_accept_lengths():
    chain = torch.tensor([[1, 2, 3, 4], [1, 9, 3, 4], [5, 2, 3, 4]])
    continuation = torch.tensor([[1, 2, 3, 0], [1, 2, 3, 4], [1, 2, 3, 4]])
    assert chain_accept_lengths(chain, continuation).tolist() == [3, 1, 0]
