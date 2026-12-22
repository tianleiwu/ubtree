"""Where does a DFlash 2 drafter lose chain acceptance? Teacher-forced per-depth diagnostics on greedy rollouts.

For every anchor (each of the first --positions response tokens, every --stride-th), with the true continuation t_j:
  recall@K    t_j in the unary top-K candidates of depth j
  unary       unary top-1 == t_j
  selector    argmax over the candidates of the selector score given the true predecessor t_{j-1} == t_j
  chain       the runtime's greedy lattice walk (leading matches = accepted drafts)
and the chain each criterion would accept (leading run of hits): unary-only chain, oracle chain (accept while t_j is a
candidate: the best any selector could do on these candidates), actual chain. Reported per suite and per response
position bucket: per-depth conditional rates P(hit_j | hits before j) and the mean accepted length 1 + run (B16).

  python -m nemochonk.eval.diag --drafter <dir> --rollouts eval/rollouts_greedy.jsonl --per-suite 24 --out diag.json
"""

import argparse
import collections
import json

import numpy as np
import torch

from muse.train_ubtree import dense_block_mask
from nemochonk.eval import tf_eval
from nemochonk.target import CAPTURE_READOUT, load_nemochonk_target

BUCKETS = ((0, 128), (128, 512), (512, 2048), (2048, 1 << 30))


@torch.no_grad()
def diag_chunk(target, draft, ids, aux, anchors, block_causal):
    device = ids.device
    length = ids.numel()
    block = int(draft.block_size)
    depth = block - 1
    window = draft.sliding_window
    ctx_start = max(0, int(anchors[0]) - (window - 1))
    ctx_end = int(anchors[-1])
    num = anchors.numel()
    offsets = torch.arange(block, device=device)
    noise = torch.full((num, block), int(draft.mask_token_id), dtype=torch.long, device=device)
    noise[:, 0] = ids[anchors]
    position_ids = torch.cat([torch.arange(ctx_start, ctx_end, device=device), (anchors[:, None] + offsets).reshape(-1)])
    mask = dense_block_mask(anchors - ctx_start, ctx_end - ctx_start, block, window, device, block_causal=block_causal)
    noise_embedding = target.raw_embed(noise)
    if getattr(draft, "_tf_mask_embedding", None) is not None:
        noise_embedding[:, 1:] = draft._tf_mask_embedding.to(noise_embedding.dtype)
    hidden = draft(position_ids=position_ids[None], noise_embedding=noise_embedding.reshape(1, num * block, -1),
                   target_hidden=aux[ctx_start:ctx_end][None],
                   attention_mask={t: mask for t in set(draft.layer_types)}).reshape(num, block, -1)[:, 1:]
    index = anchors[:, None] + 1 + offsets[:depth]
    valid = index < length
    truth = torch.where(valid, ids[index.clamp(max=length - 1)], torch.full_like(index, -1))
    selector = draft.candidate_selector
    unary = target.raw_logits(hidden).float()
    top_vals, cand = unary.topk(selector.top_k, dim=-1)
    del unary
    in_cand = cand == truth[..., None]
    recall = in_cand.any(-1)
    unary_hit = cand[..., 0] == truth
    pred = torch.cat([ids[anchors][:, None], truth[:, :-1]], dim=1).clamp(min=0)  # true predecessor per depth
    scores = selector.score_candidates(candidate_ids=cand, unary_logits=top_vals, hidden_states=hidden.float(),
                                       predecessor_ids=pred)
    sel_hit = cand.gather(-1, scores.float().argmax(-1, keepdim=True)).squeeze(-1) == truth
    lattice = selector.build_lattice(candidate_ids=cand, unary_logits=top_vals, hidden_states=hidden.float(),
                                     anchor_token_ids=ids[anchors])
    path, _ = tf_eval.lattice_walk(lattice, cand)
    chain_hit = path == truth
    return {"valid": valid, "recall": recall & valid, "unary": unary_hit & valid, "selector": sel_hit & valid,
            "chain": chain_hit & valid}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-suite", type=int, default=24)
    ap.add_argument("--positions", type=int, default=4096, help="anchor the first N response tokens")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--bidirectional", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda")
    target = load_nemochonk_target(device=device)
    draft = tf_eval.load_drafter(args.drafter, device)
    rows = [json.loads(line) for line in open(args.rollouts)]
    per = collections.Counter()
    picked = []
    for r in rows:
        if per[r["suite"]] < args.per_suite:
            per[r["suite"]] += 1
            picked.append(r)
    # stats[(group, criterion)] = [anchors with run >= j-1 (den), hits at j given prefix (num)] per depth + run sums
    depth = int(draft.block_size) - 1
    cond = collections.defaultdict(lambda: np.zeros((2, depth)))
    marg = collections.defaultdict(lambda: np.zeros((2, depth)))
    runs = collections.defaultdict(lambda: np.zeros(2))
    for i, row in enumerate(picked):
        ids = torch.tensor(row["prompt_ids"] + row["output_ids"], device=device)
        start = len(row["prompt_ids"])
        if start >= ids.numel() - 1:
            continue
        anchors = torch.arange(start, min(ids.numel() - 1, start + args.positions), args.stride, device=device)
        _, aux, _ = target.forward_features(ids[None], draft.target_layer_ids, CAPTURE_READOUT)
        aux = aux[0]
        parts = [diag_chunk(target, draft, ids, aux, piece, not args.bidirectional) for piece in anchors.split(256)]
        res = {k: torch.cat([p[k] for p in parts]).cpu().numpy() for k in parts[0]}
        offs = (anchors - start).cpu().numpy()
        for name in ("recall", "unary", "selector", "chain"):
            hits = res[name]
            lead = np.cumprod(hits, axis=1)  # hit at every depth up to j
            prev = np.concatenate([np.ones((hits.shape[0], 1), bool), lead[:, :-1].astype(bool)], axis=1)
            run = lead.sum(1)
            for b0, b1 in BUCKETS:
                sel = (offs >= b0) & (offs < b1)
                if not sel.any():
                    continue
                for group in (row["suite"], "ALL", f"pos{b0}"):  # buckets partition the anchors
                    key = (group, name)
                    v = res["valid"][sel]
                    cond[key][0] += (prev[sel] & v).sum(0)
                    cond[key][1] += (hits[sel] & prev[sel] & v).sum(0)
                    marg[key][0] += v.sum(0)
                    marg[key][1] += (hits[sel] & v).sum(0)
                    runs[key] += (sel.sum(), (1 + run[sel]).sum())
        if (i + 1) % 20 == 0:
            r = runs[("ALL", "chain")]
            print(f"{i + 1}/{len(picked)} chain mean AL {r[1] / max(1, r[0]):.3f}", flush=True)
    report = {}
    for key in runs:
        group, name = key
        c, m = cond[key], marg[key]
        report.setdefault(group, {})[name] = {
            "mean_al": round(runs[key][1] / max(1, runs[key][0]), 4),
            "anchors": int(runs[key][0]),
            "cond": [round(float(x), 4) for x in c[1] / np.maximum(c[0], 1)],
            "marg": [round(float(x), 4) for x in m[1] / np.maximum(m[0], 1)],
        }
    json.dump(report, open(args.out, "w"), indent=1)
    for group in sorted(report, key=lambda g: (g != "ALL", g)):
        print(f"== {group} (anchors {report[group]['chain']['anchors']})")
        for name in ("unary", "selector", "chain", "recall"):
            e = report[group][name]
            print(f"  {name:9s} mean AL {e['mean_al']:.3f}  cond d1..8 " + " ".join(f"{x:.2f}" for x in e["cond"][:8]))


if __name__ == "__main__":
    main()
