"""Target verify cost vs rows for the NemoChonk ONNX package (Gate 0 of the drafter plan).

Prefills a real context, then appends steps of ``r`` rows (the cost of verifying r draft rows) and reports per-step
wall time and summed GPU kernel time (CUPTI). Kernel time approximates the CUDA-graph step time the GenAI Engine
sees (graphs remove the CPU launch gaps of this graph-less runner). Distinct routed experts per step are read from
the PyTorch reference routes when ``--routes`` is given.

  PYTHONPATH=~/eval_work/py_ort_nemochonk:~/git/genai_nemochonk/tools/python/nemochonk \
  CUDA_VISIBLE_DEVICES=2 python -m nemochonk.eval.verify_cost --contexts 1024 8192 32768 --rows 1 2 4 8 12 16 32
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

PACKAGE = "/data/models/NemoChonk-Nano-95B-7A7B-Preview-ONNX/qmoe_mxfp4_int8_mtp"


def context_ids(length: int) -> list[int]:
    """A real long token stream: eval rollouts concatenated (prompt + output) until ``length``."""
    ids: list[int] = []
    with open("/home/tlwu/ubtree_nemochonk/eval/rollouts_greedy.jsonl") as f:
        for line in f:
            row = json.loads(line)
            ids.extend(row["prompt_ids"] + row["output_ids"])
            if len(ids) >= length:
                break
    while len(ids) < length:
        ids = ids + ids
    return ids[:length]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default=PACKAGE)
    parser.add_argument("--contexts", type=int, nargs="+", default=[1024, 8192, 32768])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16, 32])
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--out", default="/home/tlwu/ubtree_nemochonk/reports/verify_cost.json")
    args = parser.parse_args()

    import onnxruntime  # noqa: F401  (load ORT before torch)
    import torch
    from ort_runner import OrtNemoChonk
    from torch.profiler import ProfilerActivity, profile

    max_ctx = max(args.contexts)
    runner = OrtNemoChonk(args.package, max_tokens=max_ctx + args.steps * max(args.rows) * len(args.rows) + 4096)
    results = []
    for ctx in args.contexts:
        ids = context_ids(ctx + args.steps * max(args.rows) * len(args.rows) + 64)
        runner.reset()
        runner.prefill(ids[:ctx], chunk=4096, logits_from=ctx - 1)
        pos = ctx
        for r in args.rows:
            for _ in range(2):  # warm-up (lazy tactic profiling for new M)
                runner.forward(ids[pos : pos + r])
                pos += r
            walls, kernels = [], []
            for _ in range(args.steps):
                piece = ids[pos : pos + r]
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    t0 = time.perf_counter()
                    runner.forward(piece)
                    walls.append((time.perf_counter() - t0) * 1e3)
                events = [e for e in prof.events() if e.device_type.name == "CUDA"]
                kernels.append(sum(e.device_time for e in events) / 1e3)
                pos += r
            record = {
                "context": ctx,
                "rows": r,
                "wall_ms": round(statistics.median(walls), 3),
                "kernel_ms": round(statistics.median(kernels), 3),
            }
            results.append(record)
            print(json.dumps(record), flush=True)
    base = {(x["context"]): x["kernel_ms"] for x in results if x["rows"] == 1}
    for x in results:
        x["kernel_vs_1row"] = round(x["kernel_ms"] / base[x["context"]], 3)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print("| context | " + " | ".join(f"{r} rows" for r in args.rows) + " |")
    for ctx in args.contexts:
        cells = [x for x in results if x["context"] == ctx]
        print(f"| {ctx} | " + " | ".join(f"{x['kernel_ms']:.2f} ({x['kernel_vs_1row']:.2f}x)" for x in cells) + " |")


if __name__ == "__main__":
    main()
