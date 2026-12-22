"""Standalone timing of a NemoChonk DFlash 2 drafter graph (``dflash2.onnx``) with synthetic single-request inputs.

One draft pass: ``--ctx`` new context rows (accepted target tokens) + one block, a full sliding window of past KV.
Reports wall time and summed GPU kernel time (CUPTI) per pass; kernel time approximates the CUDA-graph replay the
GenAI Engine runs.

  PYTHONPATH=~/eval_work/py_ort_nemochonk CUDA_VISIBLE_DEVICES=2 python -m nemochonk.eval.drafter_bench \
      --package /data/models/NemoChonk-Nano-95B-7A7B-Preview-ONNX/scratch_dflash2_initB
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

PLUGIN = "/home/tlwu/git/ort_nemochonk/build/cuda13.5/Release/libonnxruntime_providers_cuda.so"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--ctx", type=int, default=4, help="new context rows per pass (accepted tokens)")
    ap.add_argument("--past", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--breakdown", action="store_true", help="also print the per-kernel time of the last pass")
    args = ap.parse_args()

    import numpy as np
    import onnxruntime as ort
    import torch
    from onnx import TensorProto
    from torch.profiler import ProfilerActivity, profile

    cfg = json.loads((args.package / "genai_config.json").read_text())
    d = cfg["model"]["dflash2"]
    block, layers, kvh, head = d["block_size"], d["num_hidden_layers"], d["num_key_value_heads"], d["head_size"]
    paged = int(cfg["engine"]["dynamic_batching"]["block_size"])
    try:
        ort.register_execution_provider_library("CUDAExecutionProvider", PLUGIN)
    except Exception as exc:  # noqa: BLE001
        if "already" not in str(exc).lower():
            raise
    so = ort.SessionOptions()
    for k, v in d.get("session_options", {}).items():
        if k not in ("provider_options", "log_id"):
            so.add_session_config_entry(k, str(v))
    dev = [x for x in ort.get_ep_devices() if x.ep_name == "CUDAExecutionProvider"][0]
    so.add_provider_for_devices([dev], {"enable_cuda_graph": "0"})
    t0 = time.time()
    sess = ort.InferenceSession(str(args.package / d["filename"]), sess_options=so)
    print(f"session {time.time() - t0:.1f}s")
    cuda = torch.device("cuda", 0)
    B, n = args.batch, args.ctx
    rows_per_req = n + block
    total_rows = B * rows_per_req
    aux = torch.randn(B * n, sess.get_inputs()[0].shape[1], dtype=torch.bfloat16, device=cuda)
    ids = torch.full((B * block,), int(d["mask_token_id"]), dtype=torch.int64, device=cuda)
    ids[::block] = 1000
    # qkv rows = [all block rows | all context rows]; per request: its context rows, then its block rows.
    qmap, brow = [], []
    for r in range(B):
        qmap += [B * block + r * n + i for i in range(n)] + [r * block + i for i in range(block)]
        brow += [r * rows_per_req + n + i for i in range(block)]
    qkv_row_map = torch.tensor(qmap, dtype=torch.int32, device=cuda)
    block_row_index = torch.tensor(brow, dtype=torch.int32, device=cuda)
    cu = torch.arange(0, (B + 1) * rows_per_req, rows_per_req, dtype=torch.int32, device=cuda)
    past = torch.full((B,), args.past, dtype=torch.int32, device=cuda)
    per_req_blocks = math.ceil((args.past + rows_per_req) / paged)
    table = torch.arange(B * per_req_blocks, dtype=torch.int32, device=cuda).reshape(B, per_req_blocks)
    caches = [torch.zeros(B * per_req_blocks, paged, kvh, head, dtype=torch.bfloat16, device=cuda)
              for _ in range(2 * layers)]
    top_k = int(d["selector_top_k"])
    cand = torch.empty(B, block - 1, top_k, dtype=torch.int32, device=cuda)
    scores = torch.empty(B, block - 1, top_k, top_k, dtype=torch.float32, device=cuda)
    onnx_type = {torch.bfloat16: TensorProto.BFLOAT16, torch.int64: TensorProto.INT64, torch.int32: TensorProto.INT32,
                 torch.float32: TensorProto.FLOAT}

    def bind(io, name, t, out=False):
        (io.bind_output if out else io.bind_input)(name, "cuda", 0, onnx_type[t.dtype], list(t.shape), t.data_ptr())

    def run():
        io = sess.io_binding()
        bind(io, "aux_hidden_states", aux)
        bind(io, "input_ids", ids)
        bind(io, "qkv_row_map", qkv_row_map)
        bind(io, "block_row_index", block_row_index)
        bind(io, "cumulative_sequence_lengths", cu)
        bind(io, "past_sequence_lengths", past)
        bind(io, "block_table", table)
        io.bind_cpu_input("attention_metadata", np.array([rows_per_req, args.past + rows_per_req, 0], dtype=np.int32))
        for i in range(layers):
            bind(io, f"past_key_values.{i}.key", caches[2 * i])
            bind(io, f"past_key_values.{i}.value", caches[2 * i + 1])
            bind(io, f"present.{i}.key", caches[2 * i], out=True)
            bind(io, f"present.{i}.value", caches[2 * i + 1], out=True)
        bind(io, "draft_candidate_ids", cand, out=True)
        bind(io, "draft_scores", scores, out=True)
        torch.cuda.synchronize()
        sess.run_with_iobinding(io)
        torch.cuda.synchronize()

    for _ in range(3):
        run()
    walls, kernels = [], []
    for _ in range(args.iters):
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            t0 = time.perf_counter()
            run()
            walls.append((time.perf_counter() - t0) * 1e3)
        kernels.append(sum(e.device_time for e in prof.events() if e.device_type.name == "CUDA") / 1e3)
    print(json.dumps({"package": str(args.package), "block": block, "ctx": n, "batch": B, "past": args.past,
                      "wall_ms": round(statistics.median(walls), 3), "kernel_ms": round(statistics.median(kernels), 3)}))
    if args.breakdown:
        per_kernel = {}
        for e in prof.events():
            if e.device_type.name == "CUDA":
                count, total = per_kernel.get(e.name, (0, 0.0))
                per_kernel[e.name] = (count + 1, total + e.device_time)
        for name, (count, total) in sorted(per_kernel.items(), key=lambda kv: -kv[1][1])[:25]:
            print(f"  {total / 1e3:7.3f} ms  x{count:3d}  {name[:110]}")


if __name__ == "__main__":
    main()
