"""Markdown result tables from final ``bench_e2e`` summaries.

  python -m muse.scripts.report_tables --prefix final > tables.md
"""

from __future__ import annotations

import argparse
import json
import os

REPORTS = os.environ.get("MUSE_REPORTS_DIR", "/home/tlwu/ubtree_muse/reports/e2e")
SUITES = [
    ("speed_qualitative", "SPEED-Bench qualitative"),
    ("speed_throughput_1k", "SPEED-Bench throughput 1k"),
    ("speed_throughput_2k", "SPEED-Bench throughput 2k"),
    ("speed_throughput_8k", "SPEED-Bench throughput 8k"),
    ("speed_throughput_16k", "SPEED-Bench throughput 16k"),
    ("speed_throughput_32k", "SPEED-Bench throughput 32k"),
    ("speed_throughput_100k", "SPEED-Bench throughput 100k"),
    ("lcb_v6", "LiveCodeBench v6"),
]
LABELS = {
    "dflash2_b16": "DFlash-2 B16",
    "dflash2_b8": "DFlash-2 B8",
    "ubtree": "UBTree B16",
}
METHODS: list = []  # set in main(): baseline first, then the other DFlash-2 block, then UBTree, then extras
EXTRAS: list = []  # (method, label) of extra UBTree profiles, each with its own speedup column


def load(prefix: str, method: str, tag: str, concurrency: int):
    path = os.path.join(REPORTS, f"{prefix}_{method}_{tag}_c{concurrency}.json")
    return json.load(open(path)) if os.path.exists(path) else None


def aggregate(summary: dict, suites: list) -> dict:
    tokens = sum(summary["suites"][s]["decode_tokens"] for s in suites if s in summary["suites"])
    rounds = sum(summary["suites"][s]["rounds"] for s in suites if s in summary["suites"])
    seconds = sum(summary["suites"][s]["decode_seconds"] for s in suites if s in summary["suites"])
    return {"al": tokens / max(1, rounds), "decode_tps": tokens / max(1e-9, seconds)}


def table(prefix: str, tag: str, concurrency: int, baseline: str) -> str:
    runs = {m: load(prefix, m, tag, concurrency) for m, _ in METHODS}
    if not all(runs.values()):
        return f"_missing runs for {tag} c{concurrency}: {[m for m, r in runs.items() if r is None]}_\n"
    lines = [
        "| Workload | " + " | ".join(label for _, label in METHODS) + f" | UBTree vs {LABELS[baseline]} |"
        + "".join(f" {label} vs {LABELS[baseline]} |" for _, label in EXTRAS),
        "|---|" + "---:|" * (len(METHODS) + 1 + len(EXTRAS)),
    ]
    speed_suites = [s for s, _ in SUITES if s.startswith("speed")]
    rows = [(s, label, None) for s, label in SUITES] + [
        (None, "**SPEED-Bench (all splits)**", speed_suites),
        (None, "**Overall**", [s for s, _ in SUITES]),
    ]
    for suite, label, group in rows:
        cells, tps = [], {}
        for method, _ in METHODS:
            stats = runs[method]["suites"].get(suite) if suite else aggregate(runs[method], group)
            tps[method] = stats["decode_tps"]
            cells.append(f"{stats['al']:.2f} / {stats['decode_tps']:.1f}")
        best = max(tps, key=tps.get)
        cells = [f"**{c}**" if m == best else c for c, (m, _) in zip(cells, METHODS)]
        ratio = tps["ubtree"] / tps[baseline]
        extra = "".join(f" {tps[m] / tps[baseline]:.3f}x |" for m, _ in EXTRAS)
        lines.append(f"| {label} | " + " | ".join(cells) + f" | **{ratio:.3f}x** |" + extra)
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefix", default="final")
    parser.add_argument(
        "--baseline",
        default="dflash2_b16",
        choices=["dflash2_b16", "dflash2_b8"],
        help="speedup reference (DFlash-2 B16 = 15 draft tokens, the model's default)",
    )
    parser.add_argument("--no-reference", action="store_true", help="omit the other DFlash-2 block size column")
    parser.add_argument("--extra", action="append", default=[], help="method=label of an extra UBTree profile column")
    args = parser.parse_args()
    other = "dflash2_b8" if args.baseline == "dflash2_b16" else "dflash2_b16"
    METHODS[:] = [(args.baseline, LABELS[args.baseline] + " (baseline)")]
    if not args.no_reference:
        METHODS.append((other, LABELS[other]))
    METHODS.append(("ubtree", LABELS["ubtree"]))
    EXTRAS[:] = [tuple(item.split("=", 1)) for item in args.extra]
    METHODS.extend(EXTRAS)
    for tag, title in (("t1", "Temperature 1.0 (top-k 20, top-p 0.95)"), ("greedy", "Greedy")):
        for concurrency in (1, 4):
            print(f"### {title}, concurrency {concurrency}\n")
            print("Each cell: acceptance length (tokens per verification step) / decode throughput (tok/s).\n")
            print(table(args.prefix, tag, concurrency, args.baseline))
    for tag in ("t1", "greedy"):
        path = os.path.join(REPORTS, f"{args.prefix}_ar_{tag}_c1_sub12.json")
        if os.path.exists(path):
            overall = json.load(open(path))["overall"]
            print(f"AR reference ({tag}, concurrency 1, first 12 requests per suite): "
                  f"{overall['decode_tps']:.1f} tok/s\n")


if __name__ == "__main__":
    main()
