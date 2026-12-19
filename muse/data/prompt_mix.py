"""Build the decontaminated training prompt mix for Muse rollout regeneration.

Sources (local parquet shards under ``--raw``):
  open-perfectblend (first human turn), OpenCodeReasoning split_0 (unique questions),
  Nemotron-Post-Training-Dataset-v2 (chat / math / stem / code / multilingual user turns),
  SWE-smith tool trajectories (agentic replays: the conversation is cut before a random assistant
  turn, and Muse regenerates that turn given the original tool outputs).

Prompts sharing >= ``--overlap-hits`` word 13-grams with any SPEED-Bench v1.1 / LCB v6 prompt are
dropped. Each row receives a reasoning effort (xhigh/high/medium/low = 35/35/20/10%).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
from typing import Iterable, Iterator

import pyarrow.parquet as pq

EFFORTS = (("xhigh", 0.35), ("high", 0.35), ("medium", 0.20), ("low", 0.10))
NGRAM = 13
_WORD = re.compile(r"\w+", re.UNICODE)

# SWE-agent's default tool bundle (registry + edit_anthropic + submit), as exposed to the trajectories.
SWE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "runs the given command directly in bash",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The bash command to execute."}
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "str_replace_editor",
            "description": (
                "Custom editing tool for viewing, creating and editing files\n"
                "* State is persistent across command calls and discussions with the user\n"
                "* If `path` is a file, `view` displays the result of applying `cat -n`. If `path` is a "
                "directory, `view` lists non-hidden files and directories up to 2 levels deep\n"
                "* The `create` command cannot be used if the specified `path` already exists as a file\n"
                "* If a `command` generates a long output, it will be truncated and marked with `<response clipped>`\n"
                "* The `undo_edit` command will revert the last edit made to the file at `path`\n"
                "Notes for using the `str_replace` command:\n"
                "* The `old_str` parameter should match EXACTLY one or more consecutive lines from the original file. Be mindful of whitespaces!\n"
                "* If the `old_str` parameter is not unique in the file, the replacement will not be performed. Make sure to include enough context in `old_str` to make it unique\n"
                "* The `new_str` parameter should contain the edited lines that should replace the `old_str`"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "enum": ["view", "create", "str_replace", "insert", "undo_edit"],
                        "description": "The commands to run. Allowed options are: `view`, `create`, `str_replace`, `insert`, `undo_edit`.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Absolute path to file or directory, e.g. `/testbed/file.py` or `/testbed`.",
                    },
                    "file_text": {
                        "type": "string",
                        "description": "Required parameter of `create` command, with the content of the file to be created.",
                    },
                    "old_str": {
                        "type": "string",
                        "description": "Required parameter of `str_replace` command containing the string in `path` to replace.",
                    },
                    "new_str": {
                        "type": "string",
                        "description": "Optional parameter of `str_replace` command containing the new string (if not given, no string will be added). Required parameter of `insert` command containing the string to insert.",
                    },
                    "insert_line": {
                        "type": "integer",
                        "description": "Required parameter of `insert` command. The `new_str` will be inserted AFTER the line `insert_line` of `path`.",
                    },
                    "view_range": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Optional parameter of `view` command when `path` points to a file. If none is given, the full file is shown. If provided, the file will be shown in the indicated line number range, e.g. [11, 12] will show lines 11 and 12. Indexing at 1 to start. Setting `[start_line, -1]` shows all lines from `start_line` to the end of the file.",
                    },
                },
                "required": ["command", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "submits the current file",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def word_ngrams(text: str) -> set[int]:
    words = _WORD.findall(text.lower())
    grams = set()
    for i in range(len(words) - NGRAM + 1):
        digest = hashlib.blake2b(" ".join(words[i : i + NGRAM]).encode(), digest_size=8)
        grams.add(int.from_bytes(digest.digest(), "little"))
    return grams


def eval_ngrams(path: str) -> set[int]:
    grams: set[int] = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            for turn in row["turns"]:
                grams |= word_ngrams(turn)
    return grams


def assign_effort(rng: random.Random) -> str:
    draw, cumulative = rng.random(), 0.0
    for effort, weight in EFFORTS:
        cumulative += weight
        if draw < cumulative:
            return effort
    return EFFORTS[-1][0]


def _parquet_rows(pattern: str, columns: list[str]) -> Iterator[dict]:
    for path in sorted(glob.glob(pattern)):
        yield from pq.read_table(path, columns=columns).to_pylist()


def open_perfectblend(raw: str) -> Iterator[dict]:
    for row in _parquet_rows(f"{raw}/open_perfectblend/data/*.parquet", ["conversations", "source"]):
        human = [t["value"] for t in row["conversations"] if t.get("from") == "human"]
        if human and human[0].strip():
            yield {"source": "open_perfectblend", "category": row["source"], "turns": [human[0]]}


def open_code_reasoning(raw: str) -> Iterator[dict]:
    seen = set()
    for row in _parquet_rows(f"{raw}/open_code_reasoning/split_0/*.parquet", ["input", "source"]):
        text = row["input"]
        if not text or text.strip() == "-" or text in seen:
            continue
        seen.add(text)
        yield {"source": "open_code_reasoning", "category": row["source"], "turns": [text]}


def nemotron(raw: str, category: str) -> Iterator[dict]:
    pattern = f"{raw}/nemotron_v2/data/{category}-*.parquet"
    for row in _parquet_rows(pattern, ["messages", "category"]):
        messages = row["messages"]
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next((m["content"] for m in messages if m["role"] == "user"), None)
        if user and user.strip():
            yield {
                "source": "nemotron_v2",
                "category": row["category"],
                "system": system or None,
                "turns": [user],
            }


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content or [] if isinstance(part, dict))


def convert_swe_messages(messages: list[dict]) -> list[dict]:
    converted = []
    for message in messages:
        role = message["role"]
        if role in ("system", "user"):
            converted.append({"role": role, "content": _text(message["content"])})
        elif role == "assistant":
            item = {"role": "assistant", "content": _text(message.get("content"))}
            calls = []
            for call in message.get("tool_calls") or []:
                arguments = call["function"].get("arguments") or "{}"
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                calls.append(
                    {
                        "id": call.get("id"),
                        "type": "function",
                        "function": {"name": call["function"]["name"], "arguments": arguments},
                    }
                )
            if calls:
                item["tool_calls"] = calls
            converted.append(item)
        elif role == "tool":
            ids = message.get("tool_call_ids") or [message.get("tool_call_id")]
            converted.append(
                {"role": "tool", "tool_call_id": ids[0], "content": _text(message["content"])}
            )
    return converted


def swe_smith(raw: str, rng: random.Random, cuts_per_trajectory: float) -> Iterator[dict]:
    for row in _parquet_rows(f"{raw}/swe_smith/data/tool-*.parquet", ["messages", "traj_id"]):
        try:
            messages = convert_swe_messages(json.loads(row["messages"]))
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        cut_points = [
            i
            for i, m in enumerate(messages)
            if m["role"] == "assistant" and i > 0 and messages[i - 1]["role"] in ("user", "tool")
        ]
        if not cut_points:
            continue
        count = int(cuts_per_trajectory) + (rng.random() < cuts_per_trajectory % 1)
        for cut in rng.sample(cut_points, min(count, len(cut_points))):
            yield {
                "source": "swe_smith",
                "category": "agentic_tool",
                "messages": messages[:cut],
                "tools": SWE_TOOLS,
                "traj_id": row["traj_id"],
                "cut": cut,
            }


def take(rows: Iterable[dict], count: int, rng: random.Random, pool_factor: int = 3) -> list[dict]:
    """Reservoir-free subsample: keep a shuffled prefix of a bounded candidate pool."""

    pool = []
    for row in rows:
        pool.append(row)
        if len(pool) >= count * pool_factor:
            break
    rng.shuffle(pool)
    return pool[:count]


def prompt_text(row: dict) -> str:
    if "turns" in row:
        return "\n".join(row["turns"])
    return "\n".join(m.get("content", "") for m in row["messages"] if m["role"] in ("user", "tool"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="/home/tlwu/ubtree_muse/raw")
    parser.add_argument("--eval-prompts", default="/home/tlwu/ubtree_muse/eval/prompts.jsonl")
    parser.add_argument("--out-dir", default="/home/tlwu/ubtree_muse/prompts")
    parser.add_argument("--dev", type=int, default=2000)
    parser.add_argument("--overlap-hits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    quotas = [
        ("open_perfectblend", open_perfectblend(args.raw), 80000, 16384),
        ("open_code_reasoning", open_code_reasoning(args.raw), 11600, 16384),
        ("nemotron_code", nemotron(args.raw, "code"), 18400, 16384),
        ("nemotron_chat", nemotron(args.raw, "chat"), 25000, 16384),
        ("nemotron_math", nemotron(args.raw, "math"), 10000, 16384),
        ("nemotron_stem", nemotron(args.raw, "stem"), 15000, 16384),
        ("nemotron_multilingual", (r for c in ("de", "es", "fr", "it", "ja") for r in take(nemotron(args.raw, f"multilingual_{c}"), 2000, rng)), 10000, 16384),
        ("swe_smith", swe_smith(args.raw, rng, 2.6), 30000, 8192),
    ]
    banned = eval_ngrams(args.eval_prompts)
    print(f"eval 13-grams: {len(banned)}", flush=True)
    rows, dropped = [], {}
    for name, source, quota, max_new in quotas:
        picked = take(source, int(quota * 1.04) + args.dev // len(quotas), rng)
        kept = []
        for row in picked:
            if len(word_ngrams(prompt_text(row)) & banned) >= args.overlap_hits:
                dropped[name] = dropped.get(name, 0) + 1
                continue
            row["max_new_tokens"] = max_new
            row["effort"] = assign_effort(rng)
            kept.append(row)
        print(f"{name}: candidates={len(picked)} kept={len(kept)} dropped={dropped.get(name, 0)}", flush=True)
        rows.extend((name, row) for row in kept)

    rng.shuffle(rows)
    per_source_dev: dict[str, int] = {}
    dev_quota = max(1, args.dev // len(quotas))
    dev, train = [], []
    for name, row in rows:
        if per_source_dev.get(name, 0) < dev_quota:
            per_source_dev[name] = per_source_dev.get(name, 0) + 1
            dev.append((name, row))
        else:
            train.append((name, row))
    targets = {name: quota for name, _, quota, _ in quotas}
    counts: dict[str, int] = {}
    final_train = []
    for name, row in train:
        if counts.get(name, 0) < targets[name]:
            counts[name] = counts.get(name, 0) + 1
            final_train.append((name, row))
    os.makedirs(args.out_dir, exist_ok=True)
    for split, items in (("train", final_train), ("dev", dev)):
        path = os.path.join(args.out_dir, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as out:
            for index, (name, row) in enumerate(items):
                row = dict(row)
                row["id"] = f"{split}/{name}/{index:07d}"
                row["mix"] = name
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {len(items)} rows to {path}")
    print("train per source:", json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
