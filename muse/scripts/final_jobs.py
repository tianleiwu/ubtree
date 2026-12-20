"""Write the final benchmark job list for :mod:`muse.scripts.run_bench_queue`.

  python -m muse.scripts.final_jobs --ubtree ckpt/s2/step_0006928 --bs1 63:16:0.5 --bs4 31:12:0.5 --out jobs.json
"""

from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ubtree", required=True)
    parser.add_argument("--bs1", required=True, help="budget:width:tail_temperature at concurrency 1")
    parser.add_argument("--bs4", required=True, help="budget:width:tail_temperature at concurrency 4")
    parser.add_argument("--dflash2-blocks", type=int, nargs="+", default=[16, 8],
                        help="DFlash-2 block sizes to benchmark (16 = the drafter's default 15 draft tokens)")
    parser.add_argument("--prefix", default="final")
    parser.add_argument("--ar-per-suite", type=int, default=12)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    methods = {f"dflash2_b{b}": (lambda c, b=b: f"dflash2:{b}") for b in args.dflash2_blocks}
    methods["ubtree"] = lambda c: f"ubtree:{args.ubtree}:{args.bs1 if c == 1 else args.bs4}"
    jobs = []
    # Long concurrency-1 runs first so the queue finishes evenly.
    for concurrency in (1, 4):
        for temperature, tag in ((1.0, "t1"), (0.0, "greedy")):
            for name, method in methods.items():
                jobs.append({
                    "name": f"{args.prefix}_{name}_{tag}_c{concurrency}",
                    "method": method(concurrency),
                    "temperature": temperature,
                    "concurrency": concurrency,
                    "per_suite": 0,
                })
    for temperature, tag in ((1.0, "t1"), (0.0, "greedy")):
        jobs.append({
            "name": f"{args.prefix}_ar_{tag}_c1_sub{args.ar_per_suite}",
            "method": "ar",
            "temperature": temperature,
            "concurrency": 1,
            "per_suite": args.ar_per_suite,
        })
    json.dump(jobs, open(args.out, "w"), indent=1)
    print(f"{len(jobs)} jobs -> {args.out}")


if __name__ == "__main__":
    main()
