"""Drafter cost on consumer GPUs: bytes read per draft over the practical memory bandwidth, plus a cost per kernel.

Rounds (``round_us``) are measurements of this model from the memory docs; the RTX 3090 has none and is scaled from the 4090 by
bandwidth. ``kernel_us`` on the RTX 5090 is fitted so that the current drafter takes its measured 353 us; the same value is
used for the other consumer cards. The output is the change of a round against the current drafter and the acceptance
ratio that pays for it. H200 rows are measurements when --measured has them.

  python cost_model.py [--measured reports/latency]
"""

import argparse
import glob
import json
import os
import sys

sys.path[:0] = ["/home/tlwu/git/ubtree_scratch", "/home/tlwu/git/ubtree_scratch/training"]
from qwen4.scratch.init import ARCHS, make_config  # noqa: E402

MB = 1e6
INT4 = 0.5 + 2 / 32  # bytes per weight: 4 bits and a BF16 scale per 32
HEAD_ROWS = 98624
GPUS = {  # practical bandwidth (bytes/us), measured or scaled round
    "RTX 5090": {"bw": 1.55e6, "round_us": 3990},
    "RTX 4090": {"bw": 0.85e6, "round_us": 11300},
    "RTX 3090": {"bw": 0.80e6, "round_us": 12000, "scaled": True},
    "RTX Spark": {"bw": 0.235e6, "round_us": 16200},
}


def drafter_cost(arch: str) -> tuple[float, int]:
    """(bytes read, kernels) of one draft."""
    cfg = make_config(arch, 8)
    dfl, sel = cfg["dflash_config"], cfg["dflash_config"]["bigram_selector"]
    h, inter, layers = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
    readers = {int(k) for k in dfl.get("kv_reader_layers", {})}
    total = len(dfl["target_layer_ids"]) * h * h * INT4 + HEAD_ROWS * h * INT4
    total += h * sel["hidden_context"] * sel["rank"] * 2
    kernels = 9 + 18 + (3 if sel["hidden_context"] == 2 else 0)  # embedding, fc; head, top-k, selector
    for layer in range(layers):
        total += 3 * h * inter * INT4
        if layer in readers:
            total += (9216 + 4096) * h * INT4 + 2048 * 2 * 256 * 2  # INT8 target cache rows
            kernels += 3 + 2 + 3  # projections and attention, mix steps are added below
        else:
            keys = dfl.get("long_window", 0) if cfg["layer_types"][layer] == "full_attention" else cfg["sliding_window"]
            total += (16 * 128 + 4 * 128 + 16 * 128) * h * INT4 + keys * 2 * 128 * 2 * 2
            kernels += 8
        kernels += 3
        if dfl.get("no_conv"):
            kernels += 2
        else:
            total += 2 * (2 * 2 * h // 16) * h * 2  # BF16 kernel projections
            kernels += 6
    if readers:
        kernels += 1
    return total, kernels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--measured", default="")
    parser.add_argument("--json", default="")
    args = parser.parse_args()
    base_bytes, base_kernels = drafter_cost("control")
    kernel_us = (353 - base_bytes / GPUS["RTX 5090"]["bw"]) / base_kernels
    measured = {}
    for path in glob.glob(os.path.join(args.measured, "*_greedy.log")) if args.measured else []:
        try:
            row = json.loads(open(path).read().strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            continue
        measured[os.path.basename(path)[:-11]] = 1000 * row["al"] / row["decode_tps"]
    print(f"current drafter: {base_bytes / MB:.0f} MB per draft, {base_kernels} kernels, {kernel_us:.2f} us per kernel (fitted)")
    share = {g: (base_bytes / v["bw"] + base_kernels * kernel_us) / v["round_us"] for g, v in GPUS.items()}
    print("share of a round: " + ", ".join(f"{g} {s:.1%}" for g, s in share.items()))
    print(f"\n{'candidate':12s} {'MB':>6s} {'kernels':>8s} " + " ".join(f"{g:>10s}" for g in GPUS) + f" {'H200 (meas.)':>13s}   break-even acceptance vs the current drafter")
    result = {}
    for arch in ARCHS:
        size, kernels = drafter_cost(arch)
        row = {
            g: 1 + ((size - base_bytes) / v["bw"] + (kernels - base_kernels) * kernel_us) / v["round_us"] for g, v in GPUS.items()
        }
        if arch in measured and "control" in measured:
            row["H200"] = measured[arch] / measured["control"]
        result[arch] = {k: round(v, 4) for k, v in row.items()}
        cells = " ".join(f"{row[g]:10.4f}" for g in GPUS)
        print(f"{arch:12s} {size / MB:6.0f} {kernels:8d} {cells} {row.get('H200', float('nan')):13.4f}   worst consumer x{max(row[g] for g in GPUS):.3f}")
    if args.json:
        json.dump(result, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
