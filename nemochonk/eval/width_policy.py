"""Offline simulation of DFlash 2 verify-width policies on teacher-forced dumps (``tf_eval --simulate N --dump``).

A dump holds, for every response position x of every request, the number of leading drafts the target accepts
(``run[x]``, up to 15) and the greedy path's per-depth confidence (``conf[x, j]``: the chosen candidate's softmax
probability over its K candidates, as the runtime computes it). A run starts at x = 0; each round a policy picks the
draft count k from the confidences, verifies k + 1 rows, accepts min(run[x], k) drafts plus one target token and
moves on. Round cost: a measured latency table ``T(rows, context)`` (GenAI Engine, ms per round), interpolated in
rows and log(context).

Policies:
  static k            k drafts every round (k = 3 / 7 / 15 are the B4 / B8 / B16 widths);
  adaptive(buckets)   GenAI's rule: expected tokens 1 + sum_s prod_{i<=s} conf_i^gamma for each bucket k, divided by
                      T(k + 1); the best rate wins (gamma fitted on the dump or given).

  python -m nemochonk.eval.width_policy --dump reports/tf/final/A8440_greedy.pt --latency reports/round_ms.json
"""

from __future__ import annotations

import argparse
import collections
import json
import math

import numpy as np
import torch

SUITE_CONTEXT = {"speed_qualitative": 250, "lcb_v6": 600, "speed_throughput_1k": 1100, "speed_throughput_2k": 2200,
                 "speed_throughput_8k": 8500, "speed_throughput_16k": 17000, "speed_throughput_32k": 33000,
                 "speed_throughput_100k": 105000}


class Latency:
    """``{"contexts": [c...], "rows": [r...], "ms": [[T(r, c) for r] for c]}`` -> interpolated T(rows, ctx)."""

    def __init__(self, path: str):
        d = json.load(open(path))
        self.ctx = np.log(np.asarray(d["contexts"], dtype=float))
        self.rows = np.asarray(d["rows"], dtype=float)
        self.ms = np.asarray(d["ms"], dtype=float)

    def __call__(self, rows: float, ctx: float) -> float:
        per_ctx = np.array([np.interp(rows, self.rows, line) for line in self.ms])
        return float(np.interp(math.log(max(ctx, 1.0)), self.ctx, per_ctx))


def fit_gamma(dumps) -> tuple[float, list]:
    """Calibration of conf -> P(accept | previous drafts accepted), p = conf**gamma, by binned least squares."""
    confs, accepts = [], []
    for d in dumps:
        run, conf, valid = d["run"].astype(int), d["conf"].astype(np.float32), d["valid"].astype(int)
        for j in range(conf.shape[1]):
            reach = (run >= j) & (valid > j)  # depth j is tried only if the first j drafts were accepted
            confs.append(conf[reach, j])
            accepts.append((run[reach] > j).astype(np.float32))
    c, a = np.concatenate(confs), np.concatenate(accepts)
    bins = np.linspace(0, 1, 21)
    table = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (c >= lo) & (c < hi)
        if m.sum() > 50:
            table.append((round(float((lo + hi) / 2), 3), round(float(a[m].mean()), 4), int(m.sum())))
    best, best_err = 1.0, float("inf")
    for gamma in np.arange(0.5, 3.01, 0.05):
        err = sum(n * (mid ** gamma - acc) ** 2 for mid, acc, n in table)
        if err < best_err:
            best, best_err = float(gamma), err
    return best, table


def run_policy(dumps, latency: Latency, policy, ctx_of) -> dict:
    per_suite = collections.defaultdict(lambda: [0.0, 0.0, 0])  # tokens, ms, rounds
    for d in dumps:
        run, conf, valid = d["run"].astype(int), d["conf"].astype(np.float32), d["valid"].astype(int)
        ctx = ctx_of(d)
        n = len(run)
        x = 0
        acc = per_suite[d["suite"]]
        while x < n:
            k = policy(conf[x], ctx)
            k = max(0, min(k, int(valid[x])))
            accepted = min(int(run[x]), k)
            tokens = min(accepted + 1, n - x)
            acc[0] += tokens
            acc[1] += latency(k + 1, ctx)
            acc[2] += 1
            x += accepted + 1
    out = {}
    for suite, (tokens, ms, rounds) in per_suite.items():
        out[suite] = {"tok_per_s": 1000 * tokens / ms, "tokens_per_round": tokens / rounds}
    tokens = sum(v[0] for v in per_suite.values())
    ms = sum(v[1] for v in per_suite.values())
    rounds = sum(v[2] for v in per_suite.values())
    out["overall"] = {"tok_per_s": 1000 * tokens / ms, "tokens_per_round": tokens / rounds}
    return out


def static(k: int):
    return lambda conf, ctx: k


def adaptive(buckets, gamma: float, latency: Latency):
    buckets = sorted(buckets)

    def pick(conf, ctx):
        p = np.clip(conf.astype(np.float64), 0, 1) ** gamma
        surv = np.cumprod(p)
        best_k, best_rate = buckets[-1], -1.0
        for k in buckets:
            rate = (1.0 + surv[:k].sum()) / latency(k + 1, ctx)
            if rate > best_rate:
                best_k, best_rate = k, rate
        return best_k

    return pick


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", nargs="+", required=True)
    ap.add_argument("--latency", required=True)
    ap.add_argument("--gamma", type=float, default=0.0, help="0 = fit on the dump")
    ap.add_argument("--buckets", default="2,4,7,11,15", help="adaptive draft counts")
    ap.add_argument("--baseline", default="", help="JSON {suite: tok/s} to compare against (e.g. MTP-3)")
    args = ap.parse_args()
    dumps = [d for path in args.dump for d in torch.load(path, weights_only=False)]
    latency = Latency(args.latency)
    gamma, table = fit_gamma(dumps)
    print("calibration (conf bin, accept rate, n):", table)
    print(f"fitted gamma {gamma:.2f}")
    gamma = args.gamma or gamma
    ctx_of = lambda d: d.get("prompt_tokens") or SUITE_CONTEXT.get(d["suite"], 1000)  # noqa: E731
    buckets = [int(b) for b in args.buckets.split(",")]
    policies = {f"static{k}": static(k) for k in (1, 2, 3, 5, 7, 11, 15)}
    policies[f"adaptive{buckets}"] = adaptive(buckets, gamma, latency)
    policies["adaptive[3,7,15]"] = adaptive([3, 7, 15], gamma, latency)
    baseline = json.load(open(args.baseline)) if args.baseline else {}
    results = {name: run_policy(dumps, latency, pol, ctx_of) for name, pol in policies.items()}
    suites = sorted({d["suite"] for d in dumps}) + ["overall"]
    header = f"{'policy':22s}" + "".join(f"{s.replace('speed_throughput_', 'tp').replace('speed_qualitative', 'qual')[:9]:>16s}"
                                         for s in suites)
    print(header)
    for name, res in results.items():
        print(f"{name:22s}" + "".join(f"{res[s]['tokens_per_round']:6.2f}/{res[s]['tok_per_s']:7.1f}  " for s in suites))
    if baseline:
        print(f"{'baseline':22s}" + "".join(f"{'':6s} {baseline.get(s, float('nan')):7.1f}  " for s in suites))


if __name__ == "__main__":
    main()
