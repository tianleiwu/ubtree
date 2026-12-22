"""Where does deployment lose acceptance? Teacher-forced chain acceptance of a drafter under ONNX numerics.

For each request (prompt + greedy rollout), the ONNX target (derived DFlash 2 package, INT8 dense + MXFP4 experts)
runs teacher-forced to give aux taps and its own greedy argmax per position. At anchors every ``--stride`` tokens:

* torch drafter (BF16) on ONNX taps, scored against the rollout (BF16-target greedy) and against the ONNX argmax;
* ONNX drafter (dflash2.onnx) on ONNX taps, scored against the ONNX argmax (what the GenAI Engine accepts).

Compare with ``tf_eval`` (torch drafter on torch taps vs the rollout) on the same requests.

  PYTHONPATH=~/eval_work/py_ort_nemochonk:$PWD:$PWD/training LD_LIBRARY_PATH=~/cuda13.5/lib64:~/cudnn9.29/lib \
      python -m nemochonk.eval.onnx_tf_check --package <pkg> --drafter <ckpt> --rollouts eval/subset_greedy30.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch

from nemochonk.eval.onnx_drafter_parity import OnnxDrafter, lattice_path, load_target_tensors

GENAI_TOOLS = "/home/tlwu/git/genai_nemochonk_tree/tools/python/nemochonk"


def leading(path: torch.Tensor, truth: torch.Tensor, depth: int) -> int:
    match = (path[:depth] == truth[:depth]).int()
    return int(torch.cumprod(match, 0).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--drafter", type=Path, required=True)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--max-anchors", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=4096)
    args = ap.parse_args()
    sys.path.insert(0, GENAI_TOOLS)
    from muse.train_ubtree import dense_block_mask
    from nemochonk.eval.tf_eval import load_drafter
    from ort_runner import OrtNemoChonk

    dev = torch.device("cuda")
    torch.backends.cuda.enable_cudnn_sdp(False)
    tensors = load_target_tensors(["tok_embeddings.weight", "output.weight"])
    embed, head = tensors["tok_embeddings.weight"].to(dev), tensors["output.weight"].to(dev)
    draft = load_drafter(str(args.drafter), dev)
    onnx_draft = OnnxDrafter(args.package)
    target = OrtNemoChonk(args.package, max_tokens=args.max_len + 64)
    block, mask_id, selector = int(draft.block_size), int(draft.mask_token_id), draft.candidate_selector
    depth = block - 1
    totals = collections.defaultdict(lambda: collections.Counter())
    for line in open(args.rollouts):
        row = json.loads(line)
        ids_list = (row["prompt_ids"] + row["output_ids"])[: args.max_len]
        start = len(row["prompt_ids"])
        if len(ids_list) - start < 2:
            continue
        target.reset()
        aux = torch.empty(len(ids_list), 5 * 3072, dtype=torch.bfloat16, device=dev)
        logits = target.forward(ids_list, fetch={"aux_hidden_states": aux})
        onnx_argmax = logits.argmax(-1)  # prediction for position i + 1
        ids = torch.tensor(ids_list, device=dev)
        anchors = list(range(start, len(ids_list) - 1, args.stride))[: args.max_anchors]
        suite = row.get("suite", "all")
        for c in anchors:
            truth_roll = torch.full((depth,), -1, device=dev)
            n = min(depth, len(ids_list) - 1 - c)
            truth_roll[:n] = ids[c + 1:c + 1 + n]
            block_ids = torch.full((block,), mask_id, dtype=torch.int64, device=dev)
            block_ids[0] = ids[c]
            with torch.no_grad():
                noise = torch.nn.functional.embedding(block_ids, embed)[None]
                pos = torch.cat([torch.arange(c, device=dev), c + torch.arange(block, device=dev)])[None]
                mask = dense_block_mask(torch.tensor([c], device=dev), c, block, draft.sliding_window, dev,
                                        block_causal=True)
                hidden = draft(position_ids=pos, noise_embedding=noise, target_hidden=aux[:c][None],
                               attention_mask={t: mask for t in set(draft.layer_types)})[0, 1:]
                unary = torch.nn.functional.linear(hidden, head).float()
                top_vals, p_cand = unary.topk(selector.top_k, dim=-1)
                p_path = selector.greedy_path(candidate_ids=p_cand[None], unary_logits=top_vals[None],
                                              hidden_states=hidden.float()[None], anchor_token_ids=ids[c:c + 1])[0]
            o_cand, o_scores = onnx_draft.run(aux[:c], block_ids)
            o_path = lattice_path(o_cand.cpu(), o_scores.cpu()).to(dev)
            # ONNX-target greedy chain truth: argmax at c, then (teacher-forced on the rollout) at c+1, ...
            # Exact only while the rollout agrees with the ONNX argmax; count accepted drafts until the first
            # position where either the draft or the rollout leaves the ONNX greedy path.
            onnx_truth = onnx_argmax[c:c + n]
            agree = torch.cumprod((onnx_truth == truth_roll[:n]).int(), 0)
            for key in (suite, "overall"):
                t = totals[key]
                t["anchors"] += 1
                for b in (3, 7, 15):
                    t[f"torch_roll_b{b + 1}"] += 1 + leading(p_path, truth_roll, b)
                    # vs ONNX greedy: draft j must equal argmax_j, and positions < j must be on the rollout path
                    # (otherwise the teacher-forced argmax is not the ONNX greedy continuation).
                    for name, path in (("torch_onnx", p_path), ("onnx_onnx", o_path)):
                        k = 0
                        while k < min(b, n) and path[k] == onnx_truth[k] and (k == 0 or agree[k - 1]):
                            k += 1
                        t[f"{name}_b{b + 1}"] += 1 + k
                t["rollout_vs_onnx_top1"] += int(onnx_truth[0] == truth_roll[0])
    for key, t in totals.items():
        a = max(1, t["anchors"])
        print(key, {k: round(v / a, 4) for k, v in sorted(t.items()) if k != "anchors"}, "anchors", t["anchors"])


if __name__ == "__main__":
    main()
