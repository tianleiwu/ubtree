"""Standard speculative-decoding evaluation sets (model-card style acceptance length) for NemoChonk drafters.

  GSM8K (openai/gsm8k main/test, 1,319), MATH-500 (HuggingFaceH4/MATH-500, 500), AIME 2026 (MathArena/aime_2026,
  30), HumanEval (openai/openai_humaneval, 164), MBPP (google-research-datasets/mbpp sanitized/test, 257),
  MT-Bench (HuggingFaceH4/mt_bench_prompts raw/question.jsonl, 80 conversations x 2 turns)

Rows use the rollout generator's format (``turns``; MT-Bench rows have two turns, the second turn's history holds the
model's own first answer). Effort high; ``max_new_tokens`` 8192 (AIME 16384). Generate reference rollouts with
``nemochonk.data.rollouts --sampling greedy|t1``; the GenAI benchmark replays their ``prompt_ids`` per turn and
reports AL = output tokens / verification steps per dataset.

  python -m nemochonk.data.std_eval --raw ~/ubtree_nemochonk/raw_std --out ~/ubtree_nemochonk/eval/std_prompts.jsonl
"""

from __future__ import annotations

import argparse
import ast
import glob
import json

import pyarrow.parquet as pq

MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
SUITES = ("gsm8k", "math500", "aime2026", "humaneval", "mbpp", "mtbench")


def _parquet(pattern: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(pattern, recursive=True)):
        rows += pq.read_table(path).to_pylist()
    return rows


def _as_list(value) -> list:
    if isinstance(value, str):
        try:
            return list(ast.literal_eval(value))
        except (ValueError, SyntaxError):
            return [value]
    return list(value)


def build(raw: str) -> list[dict]:
    rows = []

    def add(suite, index, turns, category=None, max_new=8192):
        rows.append({"id": f"std/{suite}/{index:04d}", "suite": suite, "mix": suite, "category": category,
                     "turns": turns, "nemochonk_effort": "high", "max_new_tokens": max_new})

    for i, r in enumerate(_parquet(f"{raw}/gsm8k/main/test-*.parquet")):
        add("gsm8k", i, [r["question"] + MATH_SUFFIX])
    with open(f"{raw}/math500/test.jsonl") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            add("math500", i, [r["problem"] + MATH_SUFFIX], category=r.get("subject"))
    for i, r in enumerate(sorted(_parquet(f"{raw}/aime2026/**/*.parquet"), key=lambda x: int(x["problem_idx"]))):
        add("aime2026", i, [r["problem"] + MATH_SUFFIX], max_new=16384)
    for i, r in enumerate(_parquet(f"{raw}/humaneval/**/*.parquet")):
        add("humaneval", i, ["Complete the following Python function. Return the complete function in a single "
                             f"```python code block.\n\n```python\n{r['prompt']}```"])
    for i, r in enumerate(_parquet(f"{raw}/mbpp/sanitized/test-*.parquet")):
        tests = "\n".join(_as_list(r["test_list"]))
        add("mbpp", i, [f"{r['prompt']}\nYour code should pass these tests:\n\n{tests}\n\n"
                        "Return the code in a single ```python code block."])
    with open(f"{raw}/mtbench/raw/question.jsonl") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            add("mtbench", i, list(r["prompt"]), category=r.get("category"))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="/home/tlwu/ubtree_nemochonk/raw_std")
    parser.add_argument("--out", default="/home/tlwu/ubtree_nemochonk/eval/std_prompts.jsonl")
    args = parser.parse_args()
    rows = build(args.raw)
    with open(args.out, "w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {s: sum(len(r["turns"]) for r in rows if r["suite"] == s) for s in SUITES}
    print(f"wrote {len(rows)} rows ({sum(counts.values())} calls) to {args.out}: {counts}")


if __name__ == "__main__":
    main()
