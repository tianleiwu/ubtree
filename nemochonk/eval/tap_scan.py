"""Scan tap mappings for a DFlash 2 drafter whose tap convention is uncertain (simulated greedy runs, as tf_eval).

One target pass per request captures every branch readout: MX<i> = mixer input readout of layer i, FF<i> = FFN input
readout of layer i (an 'E' layer or a '-' dense FFN), SH<i> = shortcut-MoE readout of mixer layer i, POST<b> = the final
readout (wide_residual_readout + norm) of the streams after mixer block b, FINAL = the LM-head readout. Each mapping
feeds the drafter its own aux concatenation; reports B4 / B8 / B16 simulated run tokens per round.

  python -m nemochonk.eval.tap_scan --drafter ckpt/tensorfold_A --rollouts eval/rollouts_greedy.jsonl --suites speed_qualitative \
      --max-requests 40 --simulate 512 --bidirectional --out reports/tf/tensorfold/tapscan.json
"""

import argparse
import collections
import json

import torch
import torch.nn.functional as F

from nemochonk import model as nm
from nemochonk.eval import tf_eval
from nemochonk.target import load_nemochonk_target

MAPPINGS = {
    "A_next_mixer": ["MX2", "MX20", "MX36", "MX54", "FINAL"],
    "B_own_mixer": ["MX0", "MX18", "MX34", "MX52", "MX70"],
    "C_final_readout": ["POST0", "POST10", "POST19", "POST29", "FINAL"],
    "D_ffn": ["FF1", "FF19", "FF35", "FF53", "FF71"],
    "D_ffn_final": ["FF1", "FF19", "FF35", "FF53", "FINAL"],
    "A_plus1_block": ["MX4", "MX21", "MX38", "MX56", "FINAL"],
    "A_last_ffn": ["MX2", "MX20", "MX36", "MX54", "FF71"],
    "ours_taps": ["MX5", "MX21", "MX39", "MX57", "FINAL"],
    "C_minus1": ["MX0", "POST9", "POST18", "POST28", "POST38"],
}


@torch.no_grad()
def forward_all(self, input_ids, keep, moe_chunk=16384):
    ids = input_ids.reshape(-1).to(self.device)
    T = ids.numel()
    streams = F.embedding(ids, self.embed_weight).float().unsqueeze(1).repeat(1, 3, 1).contiguous()
    reads = {}
    mixer_block = -1
    for pos, (idx, kind, has_moe) in enumerate(self.blocks):
        L = self.layers[idx]
        if kind in "M*":
            mixer_block += 1
        routed = None
        if has_moe:
            routed_in = self.read(streams, L["shortcut_read"], L["shortcut_norm"])
            if f"SH{idx}" in keep:
                reads[f"SH{idx}"] = routed_in
            routed = torch.cat([self.routed_experts(L, routed_in[s : s + moe_chunk], dequantized=s > 0)
                                for s in range(0, T, moe_chunk)])
        if kind in "M*":
            x = self.read(streams, L["mixer_conn"][0], L["mixer_norm"])
            if f"MX{idx}" in keep:
                reads[f"MX{idx}"] = x
            y = self.gdp(L, x) if kind == "M" else self.attention(L, x)
            streams = self.write(streams, L["mixer_conn"], y)
        if has_moe or kind == "-":
            x = self.read(streams, L["ffn_conn"][0], L["ffn_norm"])
            ffn_layer = idx + 1 if has_moe else idx
            if f"FF{ffn_layer}" in keep:
                reads[f"FF{ffn_layer}"] = x
            w1, w2 = (L["w1"], L["w2"]) if kind == "-" else (L["sw1"], L["sw2"])
            y = F.linear(nm._relu2(F.linear(x, w1)), w2)
            streams = self.write(streams, L["ffn_conn"], y.float() + routed.float() if routed is not None else y)
        nxt = self.blocks[pos + 1][1] if pos + 1 < len(self.blocks) else "M"
        if nxt in "M*" and f"POST{mixer_block}" in keep:
            reads[f"POST{mixer_block}"] = self.read(streams, self.readout, self.norm)
    final = self.read(streams, self.readout, self.norm)
    reads["FINAL"] = final
    return final, reads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suites", nargs="*", default=None)
    ap.add_argument("--max-requests", type=int, default=40)
    ap.add_argument("--simulate", type=int, default=512)
    ap.add_argument("--bidirectional", action="store_true")
    ap.add_argument("--mappings", nargs="*", default=list(MAPPINGS))
    args = ap.parse_args()
    device = torch.device("cuda")
    target = load_nemochonk_target(device=device)
    draft = tf_eval.load_drafter(args.drafter, device)
    rows = [json.loads(line) for line in open(args.rollouts)]
    if args.suites:
        rows = [r for r in rows if r.get("suite") in set(args.suites)]
    rows = rows[: args.max_requests]
    keep = {k for m in args.mappings for k in MAPPINGS[m]}
    acc = collections.defaultdict(lambda: collections.Counter())
    for i, row in enumerate(rows):
        ids = torch.tensor(row["prompt_ids"] + row["output_ids"], device=device)
        start = len(row["prompt_ids"])
        if start >= ids.numel() - 1:
            continue
        anchors = torch.arange(start, min(ids.numel() - 1, start + args.simulate), device=device)
        final, reads = forward_all(target.model, ids, keep)
        for name in args.mappings:
            aux = torch.cat([reads[k] for k in MAPPINGS[name]], dim=-1)
            parts = [tf_eval.draft_chunk(target, draft, ids, final, aux, piece, False, not args.bidirectional, False)
                     for piece in anchors.split(512)]
            run = torch.cat([p["run"] for p in parts])
            for d in tf_eval.CHAINS:
                tokens, steps = tf_eval.simulate_run((1 + run.clamp(max=d)).cpu().numpy())
                acc[name][f"tok_b{d + 1}"] += tokens
                acc[name][f"steps_b{d + 1}"] += steps
            acc[name]["anchors"] += anchors.numel()
        del reads
        if (i + 1) % 10 == 0:
            line = " ".join(f"{n}={acc[n]['tok_b16'] / max(1, acc[n]['steps_b16']):.3f}" for n in args.mappings)
            print(f"{i + 1}/{len(rows)} B16 run: {line}", flush=True)
    report = {n: {f"chain_b{d + 1}_run": round(c[f"tok_b{d + 1}"] / max(1, c[f"steps_b{d + 1}"]), 4)
                  for d in tf_eval.CHAINS} | {"anchors": c["anchors"], "taps": MAPPINGS[n]}
              for n, c in acc.items()}
    json.dump(report, open(args.out, "w"), indent=1)
    for n, r in sorted(report.items(), key=lambda kv: -kv[1]["chain_b16_run"]):
        print(f"{n:16s} B4 {r['chain_b4_run']:.3f}  B8 {r['chain_b8_run']:.3f}  B16 {r['chain_b16_run']:.3f}  {r['taps']}")


if __name__ == "__main__":
    main()
