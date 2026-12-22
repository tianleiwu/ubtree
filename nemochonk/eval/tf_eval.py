"""Teacher-forced drafter evaluation on NemoChonk eval rollouts (paired model selection).

For anchors every ``--stride`` generated tokens, the drafter proposes from the target's readout taps (context before
the anchor, block = [anchor token, masks]) and is scored against the rollout:

* every rollout: acceptance of the selector's chain at B4 / B8 / B16 (the block is causal, so B8 = the first 7
  depths of B16) and of lattice trees (best-first over the log-softmaxed K x K lattice, ``budget`` nodes, ``width``
  children per node) against the rollout continuation -> tokens per step = 1 + accepted. On greedy rollouts this is
  the exact greedy acceptance; on T=1 rollouts (sampled with the benchmark's top-k / top-p) it is an unbiased
  single-sample estimate of sample-and-compare verification with the same sampling parameters;
* T=1 rollouts, additionally: per-depth ``alpha_j = sum_x min(p_j, q_j)`` of the unary proposer and of the selector
  (true predecessor, candidates only) against the untruncated T=1 target, and the chain proxy
  ``1 + sum_k prod_{j<=k} alpha_j`` (training-loss diagnostics).

  python -m nemochonk.eval.tf_eval --drafter ckpt/B/step_0002000 --rollouts eval/rollouts_greedy.jsonl \
      --out reports/tf/B_2000_greedy.json
"""

from __future__ import annotations

import argparse
import collections
import heapq
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from muse.train_ubtree import dense_block_mask
from nemochonk.target import CAPTURE_READOUT, load_nemochonk_target

TREES = ((3, 3), (7, 7), (15, 12), (31, 12))
CHAINS = (3, 7, 15)


def load_drafter(path: str, device):
    from specforge.modeling.draft.dflash2 import DFlash2DraftModel
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

    config = Qwen3Config.from_pretrained(path)
    model = DFlash2DraftModel.from_pretrained(path, config=config, dtype=torch.bfloat16).to(device).eval()
    model.config._attn_implementation = "sdpa"
    model.candidate_selector.float()  # BF16 checkpoint weights, FP32 scoring (as in training)
    scale_selector(model, config.dflash_config, device)
    model._tf_mask_embedding = None
    mask_file = os.path.join(path, "mask_embedding.safetensors")
    if os.path.exists(mask_file):  # learned mask vector instead of the mask token's target embedding
        from safetensors.torch import load_file

        model._tf_mask_embedding = load_file(mask_file)["mask_embedding"].to(device=device, dtype=torch.bfloat16)
    return model


def scale_selector(model, dflash_config: dict, device) -> None:
    """Applies the per-depth scales of a folded UBTree selector: score = unary_scale[d] * unary + transition_scale[d] *
    transition, which DFlash 2's scorer computes from the unary logits and hidden states scaled per depth."""
    unary, transition = (dflash_config.get(f"selector_{k}_scale") for k in ("unary", "transition"))
    if unary is None:
        return
    alpha = torch.tensor(unary, device=device)[None, :, None]
    lam = torch.tensor(transition, device=device)[None, :, None]
    for name in ("score_candidates", "build_lattice"):
        inner = getattr(model.candidate_selector, name)

        def scaled(*, unary_logits, hidden_states, _inner=inner, **kwargs):
            return _inner(unary_logits=unary_logits * alpha, hidden_states=hidden_states * lam, **kwargs)

        setattr(model.candidate_selector, name, scaled)
    # The original walk scores one depth at a time, where the scales have no depth axis to broadcast over.
    lattice = model.candidate_selector.build_lattice
    model.candidate_selector.greedy_path = lambda **kwargs: lattice_walk(lattice(**kwargs), kwargs["candidate_ids"])[0]


def tree_accept(logp: np.ndarray, cand: np.ndarray, truth: np.ndarray, budget: int, width: int) -> int:
    """Accepted depth of a best-first lattice tree. ``logp [D, K, K]`` (pred index -> cand index; row 0 uses the
    anchor), ``cand [D, K]`` token ids, ``truth [D]`` the rollout continuation."""
    depth_max, k = cand.shape
    order = np.argsort(-logp, axis=-1)[..., :width]  # [D, K, width]
    heap = [(-logp[0, 0, c], 0, c, ()) for c in order[0, 0]]
    heapq.heapify(heap)
    children = collections.defaultdict(set)  # parent path -> chosen child token ids
    nodes = 0
    while heap and nodes < budget:
        neg, d, c, parent = heapq.heappop(heap)
        children[parent].add(int(cand[d, c]))
        nodes += 1
        path = parent + (int(cand[d, c]),)
        if d + 1 < depth_max:
            for nc in order[d + 1, c]:
                heapq.heappush(heap, (neg - logp[d + 1, c, nc], d + 1, nc, path))
    accepted, path = 0, ()
    while accepted < depth_max and int(truth[accepted]) in children.get(path, ()):
        path = path + (int(truth[accepted]),)
        accepted += 1
    return accepted


def simulate_run(lengths: np.ndarray) -> tuple[int, int]:
    """Greedy-run replay over per-position step lengths L(x) (x = 0, 1, ...): steps start at 0, then x += L(x).
    Returns (tokens, steps) within the evaluated span."""
    x, steps, tokens = 0, 0, 0
    n = len(lengths)
    while x < n:
        step = int(lengths[x])
        tokens += min(step, n - x)
        steps += 1
        x += step
    return tokens, steps


@torch.no_grad()
def lattice_walk(lattice: torch.Tensor, cand: torch.Tensor):
    """Greedy walk of ``lattice [n, D, K, K]`` (depth 0 transitions from the anchor, row 0): the chosen tokens
    ``[n, D]`` and the chosen candidate's softmax probability over the K candidates of its row (the runtime's
    per-depth confidence)."""
    n, depth, k, _ = lattice.shape
    prev = torch.zeros(n, dtype=torch.long, device=lattice.device)
    rows = torch.arange(n, device=lattice.device)
    tokens, conf = [], []
    for j in range(depth):
        row = lattice[rows, j, prev].float()
        choice = row.argmax(-1)
        conf.append(torch.softmax(row, -1)[rows, choice])
        tokens.append(cand[rows, j, choice])
        prev = choice
    return torch.stack(tokens, 1), torch.stack(conf, 1)


def draft_chunk(target, draft, ids: torch.Tensor, final: torch.Tensor, aux: torch.Tensor, anchors: torch.Tensor,
                sampled: bool, block_causal: bool, trees: bool) -> dict:
    """Draft pass + scoring for one chunk of anchors (the target features of the whole sequence are given)."""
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
    hidden = draft(
        position_ids=position_ids[None],
        noise_embedding=noise_embedding.reshape(1, num * block, -1),
        target_hidden=aux[ctx_start:ctx_end][None],
        attention_mask={t: mask for t in set(draft.layer_types)},
    ).reshape(num, block, -1)[:, 1:]
    index = anchors[:, None] + 1 + offsets[:depth]
    valid = index < length
    truth = torch.where(valid, ids[index.clamp(max=length - 1)], torch.full_like(index, -1))
    selector = draft.candidate_selector
    res = {}
    unary = target.raw_logits(hidden).float()
    top_vals, cand = unary.topk(selector.top_k, dim=-1)
    if sampled:
        teacher_logits = target.true_logits(final[(index - 1).clamp(max=length - 1)])
        p = torch.softmax(teacher_logits, -1)
        q = torch.softmax(unary, -1)
        res["alpha_unary"] = (torch.minimum(p, q).sum(-1) * valid).sum(0)
        pred = ids[(index - 1).clamp(max=length - 1)]
        scores = selector.score_candidates(candidate_ids=cand, unary_logits=top_vals, hidden_states=hidden.float(),
                                           predecessor_ids=pred)
        q_sel = torch.softmax(scores.float(), -1)
        res["alpha_selector"] = (torch.minimum(p.gather(-1, cand), q_sel).sum(-1) * valid).sum(0)
        del p, q, teacher_logits
    del unary
    lattice = selector.build_lattice(candidate_ids=cand, unary_logits=top_vals, hidden_states=hidden.float(),
                                     anchor_token_ids=ids[anchors])
    path, conf = lattice_walk(lattice, cand)
    res["run"] = torch.cumprod((path == truth).int(), dim=1).sum(1)  # leading matches
    res["conf"], res["valid"] = conf, valid
    if trees:
        logp = torch.log_softmax(lattice.float(), dim=-1).cpu().numpy()
        cand_np, truth_np = cand.cpu().numpy(), truth.cpu().numpy()
        res["tree_len"] = {
            f"b{budget}w{width}": np.array([1 + tree_accept(logp[a], cand_np[a], truth_np[a], budget, width)
                                            for a in range(num)])
            for budget, width in TREES
        }
    return res


@torch.no_grad()
def evaluate_request(target, draft, ids: torch.Tensor, response_start: int, stride: int, max_anchors: int,
                     sampled: bool, block_causal: bool = True, simulate: int = 0, trees: bool = True,
                     chunk: int = 512):
    device = target.device
    length = ids.numel()
    if response_start >= length - 1:  # prompt truncated at --max-len: no response tokens to anchor on
        return None
    if simulate:
        anchors = torch.arange(response_start, min(length - 1, response_start + simulate), device=device)
    else:
        anchors = torch.arange(response_start, length - 1, stride, device=device)[:max_anchors]
    if anchors.numel() == 0:
        return None
    final, aux, _ = target.forward_features(ids[None], draft.target_layer_ids, CAPTURE_READOUT)
    final, aux = final[0], aux[0]
    parts = [draft_chunk(target, draft, ids, final, aux, piece, sampled, block_causal, trees)
             for piece in anchors.split(chunk)]
    run = torch.cat([r["run"] for r in parts])
    valid = torch.cat([r["valid"] for r in parts])
    conf = torch.cat([r["conf"] for r in parts])
    num = anchors.numel()
    out = {"anchors": num, "valid": valid.float().sum(0).tolist()}
    if sampled:
        out["alpha_unary"] = sum(r["alpha_unary"] for r in parts).tolist()
        out["alpha_selector"] = sum(r["alpha_selector"] for r in parts).tolist()
    out["chain"] = {d: (1 + run.clamp(max=d)).sum().item() for d in CHAINS}
    # Steps start at a position x at rate 1/L(x), so tokens per step over a run is the harmonic mean of L.
    out["chain_inv"] = {d: (1.0 / (1 + run.clamp(max=d)).double()).sum().item() for d in CHAINS}
    if simulate:
        out["chain_run"] = {d: simulate_run((1 + run.clamp(max=d)).cpu().numpy()) for d in CHAINS}
    out["per_anchor"] = {"run": run.to(torch.uint8).cpu().numpy(), "conf": conf.half().cpu().numpy(),
                         "valid": valid.sum(1).to(torch.uint8).cpu().numpy()}
    if not trees:
        return out
    out["tree"], out["tree_inv"], out["tree_run"] = {}, {}, {}
    for name in parts[0]["tree_len"]:
        lengths = np.concatenate([r["tree_len"][name] for r in parts])
        out["tree"][name] = int(lengths.sum())
        out["tree_inv"][name] = float((1.0 / lengths).sum())
        if simulate:
            out["tree_run"][name] = simulate_run(lengths)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drafter", required=True)
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--max-anchors", type=int, default=48)
    parser.add_argument("--max-requests", type=int, default=0)
    parser.add_argument("--max-len", type=int, default=40000)
    parser.add_argument("--bidirectional", action="store_true", help="drafter attends to its whole block")
    parser.add_argument("--suites", nargs="*", default=None, help="only these suites")
    parser.add_argument("--no-trees", action="store_true", help="skip the lattice-tree metrics (much faster)")
    parser.add_argument("--dump", default=None,
                        help="torch.save per-anchor chain lengths and per-depth confidences (width/truncation policy "
                             "simulation)")
    parser.add_argument("--simulate", type=int, default=0,
                        help="anchor every position of the first N response tokens and replay greedy runs "
                             "(tokens per step of a real run); 0 = strided anchors only")
    args = parser.parse_args()
    device = torch.device("cuda")
    target = load_nemochonk_target(device=device)
    draft = load_drafter(args.drafter, device)
    rows = [json.loads(line) for line in open(args.rollouts)]
    if args.suites:
        rows = [r for r in rows if r.get("suite") in set(args.suites)]
    if args.max_requests:
        rows = rows[: args.max_requests]
    dumps = []
    sampled = rows[0].get("sampling", "greedy" if "greedy" in args.rollouts else "t1") != "greedy"
    per_suite = collections.defaultdict(lambda: collections.Counter())
    depth_sums = collections.defaultdict(lambda: np.zeros(int(draft.block_size) - 1))
    for i, row in enumerate(rows):
        ids = torch.tensor(row["prompt_ids"] + row["output_ids"], device=device)[: args.max_len]
        res = evaluate_request(target, draft, ids, len(row["prompt_ids"]), args.stride, args.max_anchors, sampled,
                               block_causal=not args.bidirectional, simulate=args.simulate, trees=not args.no_trees)
        if res is None:
            continue
        if args.dump:
            dumps.append({"id": row["id"], "suite": row.get("suite"), "category": row.get("category"),
                          "prompt_tokens": len(row["prompt_ids"]), **res["per_anchor"]})
        suite = row.get("suite") or row.get("mix") or "all"
        for key in (suite, "overall"):
            c = per_suite[key]
            c["anchors"] += res["anchors"]
            if sampled:
                depth_sums[(key, "unary")] += np.asarray(res["alpha_unary"])
                depth_sums[(key, "selector")] += np.asarray(res["alpha_selector"])
                depth_sums[(key, "valid")] += np.asarray(res["valid"])
            for d, v in res["chain"].items():
                c[f"chain_b{d + 1}"] += v
                c[f"inv_chain_b{d + 1}"] += res["chain_inv"][d]
            for name, v in res.get("tree", {}).items():
                c[f"tree_{name}"] += v
                c[f"inv_tree_{name}"] += res["tree_inv"][name]
            for d, (tokens, steps) in res.get("chain_run", {}).items():
                c[f"runtok_chain_b{d + 1}"] += tokens
                c[f"runstep_chain_b{d + 1}"] += steps
            for name, (tokens, steps) in res.get("tree_run", {}).items():
                c[f"runtok_tree_{name}"] += tokens
                c[f"runstep_tree_{name}"] += steps
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(rows)} requests", flush=True)
    report = {}
    for suite, c in per_suite.items():
        entry = {k: round(v / max(1, c["anchors"]), 4) for k, v in c.items()
                 if k != "anchors" and not k.startswith(("inv_", "runtok_", "runstep_"))}
        for k, v in c.items():  # simulated greedy runs: tokens per step
            if k.startswith("runtok_"):
                entry[k[7:] + "_run"] = round(v / max(1, c["runstep_" + k[7:]]), 4)
        # Harmonic means (= tokens per verification step of a real run): anchors / sum(1 / L).
        for k, v in c.items():
            if k.startswith("inv_"):
                entry[k[4:] + "_hm"] = round(c["anchors"] / max(v, 1e-9), 4)
        entry["anchors"] = c["anchors"]
        if sampled:
            valid = np.maximum(depth_sums[(suite, "valid")], 1)
            for kind in ("unary", "selector"):
                alpha = depth_sums[(suite, kind)] / valid
                entry[f"alpha_{kind}"] = [round(float(a), 4) for a in alpha]
                entry[f"chain_proxy_{kind}"] = {
                    f"b{d + 1}": round(1.0 + float(np.cumprod(alpha[:d]).sum()), 4) for d in CHAINS
                }
        report[suite] = entry
    json.dump(report, open(args.out, "w"), indent=1)
    if args.dump:
        torch.save(dumps, args.dump)
    print(json.dumps(report.get("overall"), indent=1))


if __name__ == "__main__":
    main()
