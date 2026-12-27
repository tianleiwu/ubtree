"""Paired teacher-forced comparison of Qwen4 UBTree drafters on fixed rollouts.

Every ``--stride`` generated tokens each drafter proposes a tree of ``budget`` nodes (deterministic best-first tree over its
top-16 lattice, as the ONNX runtime serves it) and the step length is 1 + the depth at which the rollout leaves the tree.
On greedy rollouts that is the greedy acceptance, on T=1 rollouts an unbiased sample of the acceptance of
sample-and-compare verification. All drafters share the target pass and the positions, so differences are paired.
Tokens per step of a run is the harmonic mean of the step lengths over uniformly spaced positions.

  python -m qwen4.scratch.sim_eval run --drafters a=ckpt/a b=/data/models/X --rollouts dev_t1.jsonl --out reports/x --shard 0 --shards 8
  python -m qwen4.scratch.sim_eval report --out reports/x --base b
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os

import numpy as np

BUDGETS = (3, 7, 15)


def tree_lengths(logp, cand, truth, budget: int):
    """``logp [n, D, K, K]`` (row 0 of depth 0 is the anchor), ``cand [n, D, K]``, ``truth [n, D]`` (-1 past the end) ->
    ``1 + accepted depth`` ``[n]`` of the ``budget`` most probable lattice nodes (children never score above parents, so
    that set is a tree)."""
    import torch

    n, depth, k, _ = logp.shape
    rows = torch.arange(n, device=logp.device)
    score, prev = logp.new_zeros(n, 1), torch.zeros(n, 1, dtype=torch.long, device=logp.device)
    on_path = torch.ones(n, 1, dtype=torch.bool, device=logp.device)
    scores, hits = [], []
    for d in range(depth):
        total = score[:, :, None] + logp[rows[:, None], d, prev]  # [n, beam, K]
        match = on_path[:, :, None] & (cand[:, d, None, :] == truth[:, d, None, None])
        score, index = total.flatten(1).topk(min(budget, total.shape[1] * k), dim=1)
        prev = index % k
        on_path = match.flatten(1).gather(1, index)
        scores.append(score)
        hits.append(on_path)
    threshold = torch.cat(scores, 1).topk(budget, dim=1).values[:, -1:]
    kept = [(h & (s >= threshold)).any(1) for h, s in zip(hits, scores)]
    return 1 + torch.stack(kept, 1).int().cumprod(1).sum(1)


def prepare(path: str, block: int, device):
    import torch
    from specforge.modeling.draft.dflash2 import DFlashGroupedConv

    from qwen4.scratch.model import ReaderAttention, load_scratch

    draft = load_scratch(path, torch.bfloat16).to(device).eval()
    draft.bigram_selector.float()
    draft.config._attn_implementation = "sdpa"
    rows = min(block, int(draft.block_size))
    draft.block_size = rows  # causal block: the first rows of a longer one are the same
    for module in draft.modules():
        if isinstance(module, DFlashGroupedConv):
            module.block_size = rows
        elif isinstance(module, ReaderAttention):
            module.block = rows
    return draft


def propose(target, draft, f, anchors, tables, k: int = 16):
    """Lattice log-probabilities ``[n, D, K, K]`` and candidates ``[n, D, K]`` of a chunk of anchors."""
    import torch
    import torch.nn.functional as F

    from muse.train_ubtree import dense_block_mask
    from qwen4.scratch.target import gather_kv

    device, block, n = anchors.device, draft.block_size, anchors.numel()
    windows = draft.windows
    start = 0 if None in windows.values() else max(0, int(anchors[0]) - (max(windows.values()) - 1))
    end = int(anchors[-1])
    offsets = torch.arange(block, device=device)
    noise = torch.full((n, block), int(draft.mask_token_id), dtype=torch.long, device=device)
    noise[:, 0] = f["ids"][anchors]
    masks = {
        kind: dense_block_mask(anchors - start, end - start, block, window, device, block_causal=True)
        for kind, window in windows.items()
    }
    extra = {"kv_features": gather_kv(f["captured"], draft.kv_layers, anchors)} if draft.kv_layers else {}
    hidden = draft(
        position_ids=torch.cat([torch.arange(start, end, device=device), (anchors[:, None] + offsets).reshape(-1)])[None],
        noise_embedding=target.raw_embed(noise).reshape(1, n * block, -1),
        target_hidden=torch.cat([f["taps"][t][start:end] for t in draft.target_layer_ids], -1)[None],
        attention_mask=masks,
        **extra,
    ).reshape(n, block, -1)
    top, rows = F.linear(hidden[:, 1:].contiguous(), f["head"][0]).float().topk(k, dim=-1)
    cand = f["head"][1][rows]
    selector = draft.bigram_selector
    gate = selector.hidden_projection(draft.selector_hidden(hidden).float())
    pred = torch.cat([f["ids"][anchors][:, None, None].expand(-1, 1, k), cand[:, :-1]], dim=1)
    state = gate[:, :, None] * F.embedding(pred, tables[0]).float()
    pair = torch.einsum("ndpr,ndcr->ndpc", state, F.embedding(cand, tables[1]).float())
    alpha, lam = selector.depth_conditioner.scale_values()
    depth = block - 1
    scores = alpha[:depth, None, None] * top[:, :, None] + lam[:depth, None, None] * pair
    return scores.log_softmax(-1), cand


def run(args) -> None:
    import torch

    from qwen4.scratch.target import load_target

    device = torch.device("cuda")
    torch.set_grad_enabled(False)
    target = load_target(device=device, ngram_device=args.ngram_device or None)
    heads = {full: target.draft_head(full) for full in (False, True)}
    drafts, tables, head_of = {}, {}, {}
    for spec in args.drafters:  # name=path, or name=path@full for the whole vocabulary instead of the served head
        name, path = spec.split("=", 1)
        head_of[name] = heads[path.endswith("@full")]
        path = path.removesuffix("@full")
        rounded = path.endswith("@rope16")
        drafts[name] = prepare(path.removesuffix("@rope16"), args.block, device)
        if rounded:  # rotary frequencies as a drafter cast to BF16 has them
            rotary = drafts[name].rotary_emb
            rotary.inv_freq = rotary.inv_freq.to(torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tables[name] = drafts[name].bigram_selector.tied_token_factorizer.full_tables(target.embed_weight)
    taps = sorted({t for d in drafts.values() for t in d.target_layer_ids})
    kv = sorted({t for d in drafts.values() for t in d.kv_layers})
    rows = [json.loads(line) for line in open(args.rollouts)]
    rows = [r for r in rows if not args.suites or r.get("suite") in args.suites]
    if args.per_suite:
        seen: collections.Counter = collections.Counter()
        kept = []
        for r in rows:
            seen[r["suite"]] += 1
            if seen[r["suite"]] <= args.per_suite:
                kept.append(r)
        rows = kept
    out = {}
    for i, row in enumerate(rows):
        if i % args.shards != args.shard:
            continue
        prompt = len(row["prompt_ids"])
        ids = torch.tensor(row["prompt_ids"] + row["output_ids"], device=device)[: args.max_len]
        end = min(ids.numel() - 1, prompt + args.max_new)
        if end <= prompt:  # an empty reply, or a prompt cut at --max-len
            continue
        anchors = torch.arange(prompt, end, args.stride, device=device)
        _, tap_values, captured = target.features(ids, taps, kv)
        f = {"ids": ids, "taps": tap_values, "captured": captured}
        for name, draft in drafts.items():
            parts = []
            f["head"] = head_of[name]
            for piece in anchors.split(args.chunk):
                logp, cand = propose(target, draft, f, piece, tables[name])
                index = piece[:, None] + 1 + torch.arange(cand.shape[1], device=device)
                truth = torch.where(index < ids.numel(), ids[index.clamp(max=ids.numel() - 1)], -1)
                parts.append(torch.stack([tree_lengths(logp, cand, truth, b) for b in BUDGETS], 1))
            out[f"{name}|{row['suite']}|{i}"] = torch.cat(parts).to(torch.uint8).cpu().numpy()
    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, f"shard{args.shard}.npz"), **out)
    print(f"shard {args.shard}: {len(out)} results", flush=True)


def report(args) -> None:
    data: dict = collections.defaultdict(dict)
    for path in glob.glob(os.path.join(args.out, "shard*.npz")):
        with np.load(path) as shard:
            for key in shard.files:
                name, suite, row = key.split("|")
                data[name][(suite, int(row))] = shard[key]
    base = args.base or next(iter(data))
    keys = sorted(data[base])
    groups: dict = collections.defaultdict(list)
    for key in keys:
        groups[key[0]].append(key)
    b = BUDGETS.index(args.budget)
    # per request: sum of 1 / L and number of positions
    inv = {n: {k: ((1.0 / v[:, b]).sum(), len(v)) for k, v in d.items()} for n, d in data.items()}

    def al(name, picked):
        total = np.array([inv[name][k] for k in picked]).sum(0)
        return total[1] / total[0]

    def score(name, by_suite):  # geometric mean over the suites
        return float(np.exp(np.mean([np.log(al(name, ks)) for ks in by_suite.values()])))

    rng = np.random.default_rng(0)
    draws = [{s: [ks[j] for j in rng.integers(0, len(ks), len(ks))] for s, ks in groups.items()} for _ in range(args.boot)]
    base_boot = np.array([score(base, d) for d in draws])
    result = {}
    print(f"budget {args.budget}, {len(keys)} requests, {sum(inv[base][k][1] for k in keys)} positions, base {base}")
    print(f"{'drafter':24s} {'geomean':>8s} {'ratio':>8s} {'+-':>7s}  " + " ".join(f"{s[-13:]:>13s}" for s in groups))
    for name in sorted(data, key=lambda m: -score(m, groups)):
        mean = score(name, groups)
        ratio = mean / score(base, groups)
        spread = float(np.std(np.array([score(name, d) for d in draws]) / base_boot))
        per = {s: round(float(al(name, ks)), 3) for s, ks in groups.items()}
        result[name] = {"geomean": round(mean, 4), "ratio": round(ratio, 4), "se": round(spread, 4), "suites": per}
        print(f"{name:24s} {mean:8.3f} {ratio:8.4f} {spread:7.4f}  " + " ".join(f"{per[s]:13.3f}" for s in groups))
    with open(os.path.join(args.out, f"report_b{args.budget}.json"), "w") as handle:
        json.dump(result, handle, indent=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["run", "report"])
    parser.add_argument("--drafters", nargs="*")
    parser.add_argument("--rollouts")
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--suites", nargs="*")
    parser.add_argument("--per-suite", type=int, default=0)
    parser.add_argument("--stride", type=int, default=7)
    parser.add_argument("--max-new", type=int, default=4096)
    parser.add_argument("--max-len", type=int, default=40000)
    parser.add_argument("--block", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--budget", type=int, default=7)
    parser.add_argument("--base", default="")
    parser.add_argument("--boot", type=int, default=300)
    parser.add_argument("--ngram-device", default="cpu")
    args = parser.parse_args()
    if args.mode == "run":
        run(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
