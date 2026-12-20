"""Run a queue of ``bench_e2e`` jobs across GPUs (one job per GPU at a time; finished jobs are skipped).

  python -m muse.scripts.run_bench_queue --gpus 0 1 2 3 --jobs jobs.json

``jobs.json``: a list of ``{"name": ..., "method": ..., "temperature": 1.0, "concurrency": 1,
"per_suite": 0, "suites": [...]}`` (``suites``/``per_suite`` optional). Summaries go to ``$MUSE_REPORTS_DIR``
and logs to ``$MUSE_LOGS_DIR``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

REPORTS = os.environ.get("MUSE_REPORTS_DIR", "/home/tlwu/ubtree_muse/reports/e2e")
LOGS = os.environ.get("MUSE_LOGS_DIR", "/home/tlwu/ubtree_muse/logs")


def command(job: dict, module: str = "muse.eval.bench_e2e") -> list:
    cmd = [
        sys.executable, "-m", job.get("module", module),
        "--method", job["method"],
        "--temperature", str(job.get("temperature", 1.0)),
        "--concurrency", str(job.get("concurrency", 1)),
        "--per-suite", str(job.get("per_suite", 0)),
        "--out", os.path.join(REPORTS, job["name"]),
    ]
    if job.get("rollouts"):
        cmd += ["--rollouts", job["rollouts"]]
    if job.get("suites"):
        cmd += ["--suites", *job["suites"]]
    cmd += [str(a) for a in job.get("extra_args", [])]
    return cmd


def gpu_free(gpu: str, limit_mib: int = 2048) -> bool:
    """True when nothing else holds memory on ``gpu`` (avoids colliding with unrelated jobs)."""

    out = subprocess.run(
        ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    try:
        return int(out.stdout.strip().splitlines()[0]) < limit_mib
    except (ValueError, IndexError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", nargs="+", required=True)
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--module", default="muse.eval.bench_e2e", help="benchmark module (e.g. qwen4.eval.bench_e2e)")
    args = parser.parse_args()
    jobs = [j for j in json.load(open(args.jobs)) if not os.path.exists(os.path.join(REPORTS, j["name"] + ".json"))]
    os.makedirs(REPORTS, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    running: dict = {}
    while jobs or running:
        for gpu, (proc, job, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                print(f"[{time.strftime('%H:%M:%S')}] gpu {gpu} finished {job['name']} (exit {proc.returncode})", flush=True)
                del running[gpu]
        for gpu in args.gpus:
            if gpu not in running and jobs and gpu_free(gpu):
                job = jobs.pop(0)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TRITON_DEFAULT_FP_FUSION="1")
                log = open(os.path.join(LOGS, f"bench_{job['name']}.log"), "w")
                proc = subprocess.Popen(command(job, args.module), env=env, stdout=log, stderr=subprocess.STDOUT)
                running[gpu] = (proc, job, log)
                print(f"[{time.strftime('%H:%M:%S')}] gpu {gpu} started {job['name']}", flush=True)
        time.sleep(10)


if __name__ == "__main__":
    main()
