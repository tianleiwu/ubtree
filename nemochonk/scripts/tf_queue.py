"""Run nemochonk.eval.tf_eval jobs over GPUs (one job per GPU at a time).

  python -m nemochonk.scripts.tf_queue --gpus 0 1 3 --out reports/tf/pilot800 \
      --drafter A=ckpt/pilot/A/step_0000800 B=ckpt/pilot/B/step_0000800 [--extra-args "--bidirectional"]

Each drafter is evaluated on the greedy and T=1 eval rollouts; results go to <out>/<name>_<greedy|t1>.json and a
summary table (chain tokens/step at B4/B8/B16 and tree budgets) is printed when all jobs are done.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROLLOUTS = {
    "greedy": "/home/tlwu/ubtree_nemochonk/eval/rollouts_greedy.jsonl",
    "t1": "/home/tlwu/ubtree_nemochonk/eval/rollouts_t1.jsonl",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--drafter", nargs="+", required=True, metavar="NAME=PATH[:ARGS]",
                        help="optional per-drafter extra tf_eval args after ':' (e.g. dom=/path:--bidirectional)")
    parser.add_argument("--modes", nargs="+", default=["greedy", "t1"])
    parser.add_argument("--extra-args", default="", help="extra tf_eval args for every job")
    parser.add_argument("--dump", action="store_true", help="also save per-anchor dumps as <out>/<name>_<mode>.pt")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jobs = []
    for item in args.drafter:
        name, rest = item.split("=", 1)
        path, _, extra = rest.partition(":")
        for mode in args.modes:
            out = os.path.join(args.out, f"{name}_{mode}.json")
            if not os.path.exists(out):
                jobs.append((name, mode, path, extra, out))
    env = dict(os.environ)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env["PYTHONPATH"] = f"{root}:{root}/training:" + env.get("PYTHONPATH", "")
    running: dict[int, tuple] = {}
    while jobs or running:
        for gpu in args.gpus:
            if gpu in running and running[gpu][0].poll() is not None:
                proc, job = running.pop(gpu)
                print(f"[{time.strftime('%H:%M:%S')}] gpu {gpu} done {job[0]}_{job[1]} (exit {proc.returncode})", flush=True)
            if gpu not in running and jobs:
                job = jobs.pop(0)
                name, mode, path, extra, out = job
                cmd = [sys.executable, "-m", "nemochonk.eval.tf_eval", "--drafter", path, "--rollouts", ROLLOUTS[mode],
                       "--out", out] + args.extra_args.split() + extra.split()
                if args.dump:
                    cmd += ["--dump", out.replace(".json", ".pt")]
                log = open(out.replace(".json", ".log"), "w")
                proc = subprocess.Popen(cmd, env={**env, "CUDA_VISIBLE_DEVICES": str(gpu)}, stdout=log,
                                        stderr=subprocess.STDOUT, cwd=root)
                running[gpu] = (proc, job)
                print(f"[{time.strftime('%H:%M:%S')}] gpu {gpu} start {name}_{mode}", flush=True)
        time.sleep(5)
    rows = []
    for item in args.drafter:
        name = item.split("=", 1)[0]
        for mode in args.modes:
            path = os.path.join(args.out, f"{name}_{mode}.json")
            if not os.path.exists(path):
                continue
            overall = json.load(open(path)).get("overall", {})
            rows.append((name, mode, overall))
    keys = ["chain_b4_run", "chain_b8_run", "chain_b16_run", "tree_b7w7_run", "tree_b15w12_run", "tree_b31w12_run"]
    print(f"{'drafter':12s} {'mode':6s} " + " ".join(f"{k:>11s}" for k in keys) + "  anchors")
    for name, mode, overall in rows:
        print(f"{name:12s} {mode:6s} " + " ".join(f"{overall.get(k, float('nan')):11.4f}" for k in keys)
              + f"  {overall.get('anchors', 0)}")


if __name__ == "__main__":
    main()
