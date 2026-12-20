"""Write the Qwen4 benchmark job list for ``muse.scripts.run_bench_queue --module qwen4.eval.bench_e2e``.

  python -m qwen4.scripts.final_jobs --ubtree ckpt/s2/step_N --bs1 15:12:0.5 --bs4 15:8:0.5 --out jobs.json

Baseline: the official DFlash-2 drafter at its default block 8 (7 draft tokens). ``--extra name=budget:width:tau``
adds UBTree profiles (e.g. an 8-row equal-cost tree).
"""

from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ubtree", required=True)
    parser.add_argument("--bs1", required=True, help="budget:width:tail_temperature at concurrency 1")
    parser.add_argument("--bs4", required=True, help="budget:width:tail_temperature at concurrency 4")
    parser.add_argument("--extra", action="append", default=[], help="name=budget:width:tail_temperature (both concurrencies)")
    parser.add_argument("--prefix", default="final")
    parser.add_argument("--ar-per-suite", type=int, default=12)
    parser.add_argument("--rollouts", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    methods = {
        "dflash2_b8": lambda c: "dflash2:8",
        "ubtree": lambda c: f"ubtree:{args.ubtree}:{args.bs1 if c == 1 else args.bs4}",
    }
    for item in args.extra:
        name, profile = item.split("=", 1)
        methods[f"ubtree_{name}"] = lambda c, profile=profile: f"ubtree:{args.ubtree}:{profile}"
    jobs = []
    for concurrency in (1, 4):
        for temperature, tag in ((1.0, "t1"), (0.0, "greedy")):
            for name, method in methods.items():
                job = {
                    "name": f"{args.prefix}_{name}_{tag}_c{concurrency}",
                    "method": method(concurrency),
                    "temperature": temperature,
                    "concurrency": concurrency,
                    "per_suite": 0,
                }
                if args.rollouts:
                    job["rollouts"] = args.rollouts
                jobs.append(job)
    for temperature, tag in ((1.0, "t1"), (0.0, "greedy")):
        job = {
            "name": f"{args.prefix}_ar_{tag}_c1_sub{args.ar_per_suite}",
            "method": "ar",
            "temperature": temperature,
            "concurrency": 1,
            "per_suite": args.ar_per_suite,
        }
        if args.rollouts:
            job["rollouts"] = args.rollouts
        jobs.append(job)
    json.dump(jobs, open(args.out, "w"), indent=1)
    print(f"{len(jobs)} jobs -> {args.out}")


if __name__ == "__main__":
    main()
