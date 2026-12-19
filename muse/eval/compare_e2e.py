"""Side-by-side table of e2e benchmark summaries (``bench_e2e`` ``.json`` outputs).

  python -m muse.eval.compare_e2e reports/e2e/a.json reports/e2e/b.json --baseline 0
"""

from __future__ import annotations

import argparse
import json
import os


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summaries", nargs="+")
    parser.add_argument("--baseline", type=int, default=0, help="index of the run speedups are relative to")
    parser.add_argument("--metric", choices=["decode_tps", "al", "mean_step_ms"], default="decode_tps")
    args = parser.parse_args()
    runs = [(os.path.basename(p).removesuffix(".json"), json.load(open(p))) for p in args.summaries]
    suites = list(runs[0][1]["suites"])
    width = max(12, *(len(name) for name, _ in runs))
    print(f"{'suite':24s}" + "".join(f"{name[:width]:>{width + 2}s}" for name, _ in runs))
    base = runs[args.baseline][1]
    for suite in suites + ["overall"]:
        cells = []
        for _, run in runs:
            stats = run["overall"] if suite == "overall" else run["suites"].get(suite)
            if stats is None or args.metric not in stats:
                cells.append(f"{'-':>{width + 2}s}")
                continue
            value = stats[args.metric]
            ref = base["overall"] if suite == "overall" else base["suites"].get(suite, {})
            ratio = value / ref[args.metric] if ref.get(args.metric) else float("nan")
            text = f"{value:.2f}" if args.metric != "decode_tps" else f"{value:.1f}"
            cells.append(f"{text + f' ({ratio:.2f}x)':>{width + 2}s}")
        print(f"{suite:24s}" + "".join(cells))


if __name__ == "__main__":
    main()
