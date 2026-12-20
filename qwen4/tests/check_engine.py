"""Exactness of the harness target engine (tree verify, commit) against chunked prefill from the same state.

Qwen4 is very sensitive to BF16 rounding (top-8-of-256 routing flips amplify any kernel difference across
40 layers: two exact attention kernels already disagree on ~6% of top-1 tokens over a 700-token prompt), so
every comparison starts from the *same* committed engine state ``S`` (snapshotted after the prompt prefill):

1. tree verify: node ``i``'s final hidden vs restoring ``S`` and prefilling the root-to-node path as a chunk;
2. commit: verify + in-graph commit of a path, then a second tree, vs restoring ``S``, prefilling the same path
   and verifying the second tree.

Prompts of ~700 and ~2600 tokens cover the dense and the sparse (top-512 block) QSA paths.

  CUDA_VISIBLE_DEVICES=2 python -m qwen4.tests.check_engine
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from qwen4.harness.target_engine import Qwen4TargetEngine
from qwen4.target import DEFAULT_TARGET_PATH, load_qwen4_text_target
from qwen4.tests.check_layers import sample_ids

STATE = ("ssm", "conv_hist", "k_cache", "v_cache", "idx_keys", "pooled", "ple_tokens", "ple_hist")


def snapshot(engine):
    return {name: getattr(engine, name).clone() for name in STATE}, list(engine.lengths)


def restore(engine, state):
    tensors, lengths = state
    for name, value in tensors.items():
        getattr(engine, name).copy_(value)
    engine.lengths = list(lengths)


def random_tree(nodes: int, max_depth: int, generator):
    parents, depths = [-1], [0]
    for i in range(1, nodes):
        while True:
            p = int(torch.randint(0, i, (1,), generator=generator))
            if depths[p] < max_depth:
                break
        parents.append(p)
        depths.append(depths[p] + 1)
    return parents, depths


def path_of(parents, node):
    path = []
    while node >= 0:
        path.append(node)
        node = parents[node]
    return path[::-1]


def agreement(target, ours, ref):
    cos = F.cosine_similarity(ours.float(), ref.float(), dim=-1)
    lo, lr = target.true_logits(ours).log_softmax(-1), target.true_logits(ref).log_softmax(-1)
    kl = (lr.exp() * (lr - lo)).sum(-1)
    top = (lo.argmax(-1) == lr.argmax(-1)).float()
    return cos, kl, top


def verify_tree(engine, tokens, parents, depths, commit_path=None):
    device = engine.device
    t = torch.tensor([tokens], device=device)
    d = torch.tensor([depths], device=device)
    p = torch.tensor([parents], device=device)
    valid = torch.ones_like(t, dtype=torch.bool)
    engine.post = None
    if commit_path is not None:
        width = 16
        path_t = torch.tensor([commit_path + [0] * (width - len(commit_path))], device=device)
        path_v = torch.arange(width, device=device)[None] < len(commit_path)

        def post(final, aux, slots, starts, *inputs):
            engine.commit_device(slots, starts, path_t, path_v)
            return ()

        engine.post = post
    out = engine.verify([0], t, d, None, (t, p, valid))
    engine.post = None
    return out.final_hidden[0]


@torch.no_grad()
def per_layer(engine, base, tokens, parents, depths, prompt_len, layers):
    """Layer-local agreement: for every node and layer, the verify output vs ``_prefill_layer`` over the node's
    path from the committed state, both fed the verify's own input streams (no cross-layer amplification)."""

    recorded = {}
    restore(engine, base)
    engine.stream_hook = lambda layer, streams: recorded.__setitem__(layer, streams.clone())
    verify_tree(engine, tokens, parents, depths)
    engine.stream_hook = None
    worst = {layer: 1.0 for layer in layers}
    rel = {layer: 0.0 for layer in layers}
    device = engine.device
    for node in range(len(tokens)):
        path = path_of(parents, node)
        restore(engine, base)
        ids = torch.tensor([tokens[n] for n in path], device=device)
        positions = torch.arange(prompt_len, prompt_len + len(path), device=device)
        cos, sin = engine.model.rope.cos_sin(positions, torch.bfloat16)
        for layer in layers:
            streams_in = recorded[layer][0, path]
            out, _ = engine._prefill_layer(0, layer, streams_in, ids, prompt_len, prompt_len + len(path), cos, sin)
            ours = recorded[layer + 1][0, node].float()
            ref = out[-1].float()
            update_ref = ref - streams_in[-1].float()
            c = F.cosine_similarity(ours - streams_in[-1].float(), update_ref, dim=0).item()
            worst[layer] = min(worst[layer], c)
            rel[layer] = max(rel[layer], ((ours - ref).norm() / update_ref.norm().clamp_min(1e-6)).item())
    for layer in layers:
        kind = engine.cfg.layer_types[layer]
        print(f"    layer {layer:2d} ({kind}): worst update cos {worst[layer]:.6f}, max rel err {rel[layer]:.4f}")


@torch.no_grad()
def run_case(target, engine, prompt, nodes, generator, *, chunk):
    engine.prefill_chunk = chunk
    engine.reset(0)
    engine.prefill(0, prompt)
    base = snapshot(engine)
    parents, depths = random_tree(nodes, engine.max_depth, generator)
    tokens = torch.randint(0, 200000, (nodes,), generator=generator).tolist()
    print(f"  per-layer (P={len(prompt)}, {nodes} nodes, max depth {max(depths)}):", flush=True)
    per_layer(engine, base, tokens, parents, depths, len(prompt), [0, 1, 2, 3, 7, 38, 39])
    restore(engine, base)
    finals = verify_tree(engine, tokens, parents, depths)
    mode = engine._mode
    refs = []
    for node in range(nodes):
        restore(engine, base)
        last, _ = engine.prefill(0, torch.tensor([tokens[n] for n in path_of(parents, node)], device=engine.device))
        refs.append(last)
    cos, kl, top = agreement(target, finals, torch.stack(refs))
    print(
        f"  verify ({mode}, P={len(prompt)}, {nodes} nodes, max depth {max(depths)}): cos min {cos.min():.5f} "
        f"mean {cos.mean():.5f}; KL mean {kl.mean():.5f} max {kl.max():.4f}; top1 {top.mean():.3f}",
        flush=True,
    )
    # Commit the path through the last node, then verify a second tree.
    commit = path_of(parents, nodes - 1)
    parents2, depths2 = random_tree(nodes, engine.max_depth, generator)
    tokens2 = torch.randint(0, 200000, (nodes,), generator=generator).tolist()
    restore(engine, base)
    verify_tree(engine, tokens, parents, depths, commit_path=commit)
    engine.advance(0, len(commit))
    finals_commit = verify_tree(engine, tokens2, parents2, depths2)
    restore(engine, base)
    engine.prefill(0, torch.tensor([tokens[n] for n in commit], device=engine.device))
    finals_prefill = verify_tree(engine, tokens2, parents2, depths2)
    cos, kl, top = agreement(target, finals_commit, finals_prefill)
    print(
        f"  commit {len(commit)} tokens then verify ({engine._mode}): cos min {cos.min():.5f} mean {cos.mean():.5f}; "
        f"KL mean {kl.mean():.5f} max {kl.max():.4f}; top1 {top.mean():.3f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default=DEFAULT_TARGET_PATH)
    parser.add_argument("--nodes", type=int, default=16)
    parser.add_argument("--ngram-device", default=None)
    parser.add_argument(
        "--shared-expert-only", action="store_true",
        help="drop the routed experts (both paths) so top-8 routing flips cannot amplify kernel rounding",
    )
    args = parser.parse_args()
    target = load_qwen4_text_target(args.target, device="cuda", ngram_device=args.ngram_device)
    engine = Qwen4TargetEngine(
        target, max_batch=1, max_len=8192, capture_layers=[20, 24, 28, 32, 36], max_nodes=64, use_graphs=False
    )
    if args.shared_expert_only:
        engine._moe = lambda layer, x: engine.model.shared_expert(layer, x.reshape(-1, x.shape[-1])).view(x.shape)
    generator = torch.Generator().manual_seed(0)
    for length, chunk in ((700, 256), (2600, 1024)):
        print(f"prompt {length} tokens, prefill chunk {chunk}", flush=True)
        prompt = sample_ids(args.target, length).to(engine.device)
        run_case(target, engine, prompt, args.nodes, generator, chunk=chunk)


if __name__ == "__main__":
    main()
