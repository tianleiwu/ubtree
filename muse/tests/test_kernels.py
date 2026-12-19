import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _random_tree(nodes: int, max_depth: int, gen: torch.Generator):
    parent = [-1]
    depth = [0]
    for i in range(1, nodes):
        while True:
            p = int(torch.randint(0, i, (1,), generator=gen))
            if depth[p] < max_depth:
                break
        parent.append(p)
        depth.append(depth[p] + 1)
    order = sorted(range(nodes), key=lambda i: (depth[i], i))
    remap = {old: new for new, old in enumerate(order)}
    parent = [(-1 if parent[o] < 0 else remap[parent[o]]) for o in order]
    depth = [depth[o] for o in order]
    anc = torch.zeros(nodes, nodes, dtype=torch.bool)
    for i in range(nodes):
        j = i
        while j >= 0:
            anc[i, j] = True
            j = parent[j]
    return torch.tensor(depth), anc


def _reference(q, k_new, v_new, k_cache, v_cache, starts, slots, depths, ancestors, window_left, scale):
    batch, nodes, heads, dim = q.shape
    group = heads // k_new.shape[2]
    out = torch.empty_like(q, dtype=torch.float32)
    for b in range(batch):
        p, s = int(starts[b]), int(slots[b])
        for i in range(nodes):
            lo = 0 if window_left is None else max(0, p + int(depths[b, i]) - window_left)
            keys = torch.cat([k_cache[s, lo:p], k_new[b]], 0).float()
            vals = torch.cat([v_cache[s, lo:p], v_new[b]], 0).float()
            vis = torch.cat(
                [torch.ones(p - lo, dtype=torch.bool, device=q.device),
                 ancestors[b, i] if ancestors is not None else torch.ones(nodes, dtype=torch.bool, device=q.device)]
            )
            keys = keys.repeat_interleave(group, dim=1)
            vals = vals.repeat_interleave(group, dim=1)
            scores = torch.einsum("hd,khd->hk", q[b, i].float(), keys) * scale
            scores = scores.masked_fill(~vis[None], float("-inf"))
            out[b, i] = torch.einsum("hk,khd->hd", torch.softmax(scores, -1), vals)
    return out


@pytest.mark.parametrize(
    "case",
    [
        dict(name="global-tree", heads=32, kv=2, nodes=31, local=False, ancestors=True),
        dict(name="local-tree", heads=32, kv=2, nodes=31, local=True, ancestors=True),
        dict(name="local-chain", heads=32, kv=2, nodes=8, local=True, ancestors=True),
        dict(name="draft-block", heads=32, kv=8, nodes=16, local=True, ancestors=False),
    ],
    ids=lambda c: c["name"],
)
def test_tree_attention_matches_dense(case):
    from sgl_fa3 import flash_attn_with_kvcache

    from muse.harness.kernels import tree_attention

    gen = torch.Generator().manual_seed(0)
    dev = "cuda"
    dim, window_left, boundary = 128, 2047, 16
    heads, kv, nodes = case["heads"], case["kv"], case["nodes"]
    starts = torch.tensor([1, 700, 3000, 2047 - 3], device=dev)
    slots = torch.tensor([3, 0, 2, 1], device=dev)
    batch = len(starts)
    k_cache = torch.randn(4, 4096, kv, dim, generator=gen).to(dev, torch.bfloat16)
    v_cache = torch.randn(4, 4096, kv, dim, generator=gen).to(dev, torch.bfloat16)
    q = torch.randn(batch, nodes, heads, dim, generator=gen).to(dev, torch.bfloat16)
    k_new = torch.randn(batch, nodes, kv, dim, generator=gen).to(dev, torch.bfloat16)
    v_new = torch.randn(batch, nodes, kv, dim, generator=gen).to(dev, torch.bfloat16)
    if case["ancestors"]:
        trees = [_random_tree(nodes, boundary - 1, gen) for _ in range(batch)]
        depths = torch.stack([t[0] for t in trees]).to(dev)
        ancestors = torch.stack([t[1] for t in trees]).to(dev)
    else:
        depths = torch.arange(nodes).expand(batch, nodes).contiguous().to(dev)
        ancestors = None
    scale = dim**-0.5
    expected = _reference(
        q, k_new, v_new, k_cache, v_cache, starts, slots, depths, ancestors,
        window_left if case["local"] else None, scale,
    )

    leftpad = (starts - window_left + boundary).clamp(min=0) if case["local"] else None
    prefix_out, prefix_lse = flash_attn_with_kvcache(
        q, k_cache, v_cache,
        cache_seqlens=starts.to(torch.int32), cache_batch_idx=slots.to(torch.int32),
        cache_leftpad=None if leftpad is None else leftpad.to(torch.int32),
        softmax_scale=scale, causal=False, return_softmax_lse=True,
    )[:2]
    cache_before = k_cache.clone()
    got = tree_attention(
        q, k_new, v_new, k_cache, v_cache, starts, slots, scale=scale,
        prefix_out=prefix_out, prefix_lse=prefix_lse, depths=depths, ancestors=ancestors,
        boundary=boundary if case["local"] else 0, window_left=window_left, write_cache=True,
    )
    err = (got.float() - expected).abs().max().item()
    assert err < 2e-2, err
    for b in range(batch):
        p, s = int(starts[b]), int(slots[b])
        assert torch.equal(k_cache[s, p : p + nodes], k_new[b])
        assert torch.equal(v_cache[s, p : p + nodes], v_new[b])
        assert torch.equal(k_cache[s, :p], cache_before[s, :p])
