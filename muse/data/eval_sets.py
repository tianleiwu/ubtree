"""Build evaluation prompt sets (SPEED-Bench v1.1 and LiveCodeBench v6) as JSONL conversations.

Each output row: ``{"id", "suite", "category", "system", "turns": [user messages...]}``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import pyarrow.parquet as pq

SPEED_ROOT = "/home/tlwu/eval_work/speed-bench-v1.1/speed"
SPEED_SPLITS = (
    "qualitative",
    "throughput_1k",
    "throughput_2k",
    "throughput_8k",
    "throughput_16k",
    "throughput_32k",
    "throughput_100k",
)
LCB_GLOB = (
    "/home/tlwu/.cache/huggingface/hub/datasets--livecodebench--code_generation_lite/"
    "snapshots/*/test6.jsonl"
)

# Official LiveCodeBench code-generation chat prompt (lcb_runner/prompts/code_generation.py).
LCB_SYSTEM = (
    "You are an expert Python programmer. You will be given a question (problem specification) "
    "and will generate a correct Python program that matches the specification and passes all tests."
)
LCB_STDIN_FORMAT = (
    "### Format: Read the inputs from stdin solve the problem and write the answer to stdout "
    "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
    "Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes "
    "output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n"
)


def speed_rows(split: str):
    table = pq.read_table(os.path.join(SPEED_ROOT, split, "test.parquet")).to_pylist()
    for row in table:
        yield {
            "id": f"speed/{split}/{row['question_id']}",
            "suite": f"speed_{split}",
            "category": row["category"],
            "system": None,
            "turns": list(row["turns"]),
        }


def lcb_prompt(problem: dict) -> str:
    prompt = f"### Question:\n{problem['question_content']}\n\n"
    starter = problem.get("starter_code") or ""
    if starter.strip():
        prompt += (
            "### Format: You will use the following starter code to write the solution to the "
            "problem and enclose your code within delimiters.\n"
            f"```python\n{starter}\n```\n\n"
        )
    else:
        prompt += LCB_STDIN_FORMAT
    return prompt + "### Answer: (use the provided format with backticks)\n\n"


def lcb_rows():
    paths = sorted(glob.glob(LCB_GLOB))
    if not paths:
        raise FileNotFoundError(LCB_GLOB)
    with open(paths[0], encoding="utf-8") as handle:
        for line in handle:
            problem = json.loads(line)
            yield {
                "id": f"lcb_v6/{problem['question_id']}",
                "suite": "lcb_v6",
                "category": f"{problem['platform']}_{problem['difficulty']}",
                "system": LCB_SYSTEM,
                "turns": [lcb_prompt(problem)],
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="/home/tlwu/ubtree_muse/eval/prompts.jsonl")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    count = 0
    with open(args.output, "w", encoding="utf-8") as out:
        for split in SPEED_SPLITS:
            for row in speed_rows(split):
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
        for row in lcb_rows():
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    print(f"wrote {count} prompts to {args.output}")


if __name__ == "__main__":
    main()
