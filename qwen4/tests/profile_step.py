"""Profile harness decode steps (CUDA-graph replays excluded from kernel attribution: graphs are disabled).

  CUDA_VISIBLE_DEVICES=7 python -m qwen4.tests.profile_step --method dflash2:8 --steps 10
"""

from __future__ import annotations

import argparse
import time

import torch

from muse.harness.decoder import Request
from muse.harness.speculative import SamplingParams
from qwen4.eval.bench_e2e import build, parse_method
from qwen4.target import load_qwen4_text_target
from qwen4.tests.check_layers import sample_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="dflash2:8")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--prompt", type=int, default=2000)
    parser.add_argument("--graphs", action="store_true", help="time with CUDA graphs (no kernel table)")
    parser.add_argument("--moe", default="grouped")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    device = torch.device("cuda")
    target = load_qwen4_text_target(device=device)
    method, draft, block = parse_method(args.method, device)
    sampling = SamplingParams(temperature=args.temperature)
    engine, draft_engine, decoder = build(
        target, method, draft, block, sampling, max_batch=1, max_len=args.prompt + 4096, moe_backend=args.moe
    )
    engine._graphed.enabled = args.graphs
    if draft_engine is not None:
        draft_engine._graphed.enabled = args.graphs
    prompt = sample_ids("/data/models/Qwen4-35B-A3B", args.prompt).tolist()
    state = decoder._admit(0, Request("p", prompt, 1 << 30))
    state.finish = None
    active = {0: state}
    for _ in range(3):
        decoder.step(active)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.steps):
        decoder.step(active)
    torch.cuda.synchronize()
    print(f"mean step {(time.perf_counter() - start) / args.steps * 1000:.2f} ms (graphs={args.graphs})")
    if args.graphs:
        return
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        for _ in range(args.steps):
            decoder.step(active)
        torch.cuda.synchronize()
    table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=40, max_name_column_width=70)
    print(table)


if __name__ == "__main__":
    main()
