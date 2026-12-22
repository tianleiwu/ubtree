"""Build a decontaminated coding + long-context agentic prompt set for NemoChonk drafter training (phase 2).

The drafter is weakest where NemoChonk writes code (LiveCodeBench is the one benchmark workload where MTP-3 still wins
at concurrency 1) and on long contexts. This builder adds prompts only; NemoChonk regenerates every response on-policy
(``nemochonk.data.rollouts``). Families:

  cp            nvidia/Nemotron-SFT-Competitive-Programming-v2, Python split: one prompt per unique ``question_id``
                (``cp_seen``: up to 9,000 questions the original mix already held, re-sampled for more code tokens).
                The problem text is re-templated: 60% LiveCodeBench style (the LCB eval's system prompt and ### Question /
                ### Format / ### Answer sections), 40% the dataset's own instruction.
  exercism, sql CP-v2 Exercism (Aider-style edit requests) and Text-to-SQL prompts (system + first user turn)
  codefeedback  m-a-p/CodeFeedback-Filtered-Instruction queries
  magicoder     ise-uiuc/Magicoder-OSS-Instruct-75K problems
  codex         Modotte/CodeX-7M-Non-Thinking prompts (the downloaded shards)
  agent         open-thoughts/AgentTrove trajectories (the downloaded shards; terminus-2 format: environment output in
                user turns) cut before an assistant turn so the prefix (task, earlier actions, terminal output) has a
                sampled 2K-48K tokens; NemoChonk writes the next turn. Per-source quotas favour code (SWE-smith,
                r2egym, repo scaffolds, inferred bugs, contests) plus Qasper for long-document reasoning.

Decontamination: word 13-grams (>= 3 shared) against SPEED-Bench v1.1 + LiveCodeBench v6 and the six standard datasets
(GSM8K, MATH-500, AIME 2026, HumanEval, MBPP, MT-Bench). Non-agent prompts that already appear in the original prompt mix
(>= 8 shared 13-grams with one original prompt) are dropped, so the set adds new problems; exact duplicates across the
families are dropped too.

  python -m nemochonk.data.code_mix --raw ~/ubtree_nemochonk/raw_code --out-dir ~/ubtree_nemochonk/prompts
"""

from __future__ import annotations

import argparse
import ast
import collections
import glob
import hashlib
import json
import multiprocessing as mp
import os
import random

import orjson
import pyarrow.parquet as pq

from muse.data.prompt_mix import word_ngrams

EVAL_FILES = ("/home/tlwu/ubtree_muse/eval/prompts.jsonl", "/home/tlwu/ubtree_nemochonk/eval/std_prompts.jsonl")
ORIGINAL_MIX = "/home/tlwu/ubtree_nemochonk/prompts/train_shuffled.jsonl"
QUOTAS = {"cp": 24000, "cp_seen": 9000, "exercism": 4000, "sql": 6000, "codefeedback": 20000, "magicoder": 5000,
          "codex": 12000}
AGENT_QUOTAS = {
    "swesmith": 3000, "r2egym": 2000, "repo scaffold": 1500, "Inferred Bugs": 1000, "multifile composition": 300,
    "freelancer": 2500, "exp_tas": 1500, "code_contests": 1000, "codeforces": 600, "stack_exchange": 1000, "staqc": 500,
    "nl2bash": 600, "Qasper": 1500, "neulab": 300, "Nemotron Prism": 300, "taskmaster": 300, "unknown": 500,
    "Self-Instruct Naive": 300, "puzzles": 300,
}
EFFORTS = {
    "cp": (("high", 0.6), ("max", 0.2), ("low", 0.2)),
    "instruct": (("high", 0.5), ("low", 0.4), ("max", 0.1)),
    "agent": (("high", 0.5), ("low", 0.5)),
}
MAX_NEW = {"cp": 12288, "instruct": 8192, "agent": 4096}
MAX_PROMPT_TOKENS = {"cp": 8192, "instruct": 8192, "agent": 28000}  # agent: prefix + 4K new tokens fit the 32K train length
MIN_PROMPT_TOKENS = {"cp": 64, "instruct": 16, "agent": 2000}
# (low, high, weight) prefix token targets for agent rows.
AGENT_LENGTHS = ((2000, 8000, 0.20), (8000, 16000, 0.35), (16000, 27000, 0.45))
CHARS_PER_TOKEN = 3.66  # median over AgentTrove prefixes

LCB_SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will "
              "generate a correct Python program that matches the specification and passes all tests.")
LCB_FORMAT = ("### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
              "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
              "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n"
              "# YOUR CODE HERE\n```\n\n### Answer: (use the provided format with backticks)\n\n")
CP_MARKER = "```python\n# Your code here\n```\n\n"

_BANNED: set[int] = set()
_INDEX: dict[int, list[int]] = {}


def pick(rng: random.Random, table) -> str:
    draw, acc = rng.random(), 0.0
    for value, weight in table:
        acc += weight
        if draw < acc:
            return value
    return table[-1][0]


def eval_grams() -> set[int]:
    grams: set[int] = set()
    for path in EVAL_FILES:
        with open(path) as f:
            for line in f:
                turns = json.loads(line)["turns"]
                for turn in json.loads(turns) if isinstance(turns, str) else turns:
                    grams |= word_ngrams(turn)
    return grams


def _init_banned(grams: set[int]) -> None:
    global _BANNED
    _BANNED = grams


def _contaminated(text: str) -> bool:
    return len(word_ngrams(text) & _BANNED) >= 3


def _seen_chunk(lines: list[str]) -> list[int]:
    """Candidates (indices) with >= 8 sampled 13-grams in one original prompt."""
    hit = set()
    for line in lines:
        row = json.loads(line)
        turns = row.get("turns") or []
        text = "\n".join(turns if isinstance(turns, list) else [str(turns)])
        counts = collections.Counter()
        for gram in word_ngrams(text):
            for cand in _INDEX.get(gram, ()):
                counts[cand] += 1
        hit.update(c for c, n in counts.items() if n >= 8)
    return list(hit)


def text_of(messages: list[dict]) -> str:
    return "\n".join(m["content"] for m in messages)


def check_text(row: dict) -> str:
    """Text for the contamination and novelty checks: the problem for re-templated contest questions, otherwise the
    non-system turns (instruction templates and system prompts are boilerplate shared with eval and original prompts)."""
    if "problem" in row:
        return row["problem"]
    return "\n".join(m["content"] for m in row["messages"] if m["role"] != "system")


def load_cp(raw: str) -> list[dict]:
    """One prompt per unique question of the Python split (first occurrence)."""
    seen, rows = set(), []
    for path in sorted(glob.glob(f"{raw}/nemotron_cp/data/competitive_programming_python_*.jsonl")):
        with open(path, "rb") as f:
            for line in f:
                try:
                    r = orjson.loads(line)
                except orjson.JSONDecodeError:
                    continue
                qid = r.get("question_id")
                if not qid or qid in seen:
                    continue
                seen.add(qid)
                content = r["messages"][0]["content"]
                if CP_MARKER not in content:
                    continue
                problem = content.split(CP_MARKER, 1)[1].strip()
                rows.append({"key": f"cp/{qid}", "problem": problem, "original": content,
                             "source": str(r.get("dataset")), "difficulty": str(r.get("difficulty"))})
        print(f"{path}: {len(rows)} unique questions", flush=True)
    return rows


def before_answer(messages) -> list[dict] | None:
    """The conversation before its final assistant answer (Exercism rows hold an example exchange and a "files added"
    turn before the real request)."""
    if isinstance(messages, str):
        messages = ast.literal_eval(messages)
    out = [{"role": m["role"], "content": m["content"]} for m in messages]
    while out and out[-1]["role"] == "assistant":
        out.pop()
    return out if out and out[-1]["role"] == "user" and all(m["content"] for m in out) else None


def load_jsonl_messages(path: str, family: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            msgs = before_answer(r["messages"])
            if msgs:
                rows.append({"key": f"{family}/{r.get('uuid', 'row')}/{i}", "messages": msgs})  # uuids repeat
    return rows


def load_instruct(raw: str) -> dict[str, list[dict]]:
    out = {"exercism": load_jsonl_messages(f"{raw}/nemotron_cp/data/exercism.jsonl", "exercism"),
           "sql": load_jsonl_messages(f"{raw}/nemotron_cp/data/text_to_sql.jsonl", "sql")}
    out["codefeedback"] = []
    with open(glob.glob(f"{raw}/codefeedback/*.jsonl")[0]) as f:
        for i, line in enumerate(f):
            q = json.loads(line)["query"].strip()
            out["codefeedback"].append({"key": f"codefeedback/{i}", "messages": [{"role": "user", "content": q}]})
    out["magicoder"] = []
    with open(glob.glob(f"{raw}/magicoder/*.jsonl")[0]) as f:
        for i, line in enumerate(f):
            q = json.loads(line)["problem"].strip()
            out["magicoder"].append({"key": f"magicoder/{i}", "messages": [{"role": "user", "content": q}]})
    out["codex"] = []
    for path in sorted(glob.glob(f"{raw}/codex7m/data/*.parquet")):
        for i, q in enumerate(pq.read_table(path, columns=["input"]).column("input").to_pylist()):
            if q and q.strip():
                out["codex"].append({"key": f"codex/{os.path.basename(path)}/{i}",
                                     "messages": [{"role": "user", "content": q.strip()}]})
    return out


def _normalize(conv) -> tuple[list[dict], list[tuple[int, int]]] | None:
    """Alternating user / assistant turns (consecutive turns of one role merged) and the cut points: (index of an
    assistant turn, characters before it)."""
    msgs = []
    for m in conv:
        role = "assistant" if m["role"] == "assistant" else "user"
        content = m["content"] or ""
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n\n" + content
        else:
            msgs.append({"role": role, "content": content})
    if not msgs or msgs[0]["role"] != "user":
        return None
    if any(m["role"] == "assistant" and not m["content"].strip() for m in msgs):
        return None  # the chat template rejects empty assistant turns
    cuts, chars = [], 0
    for k, m in enumerate(msgs):
        if m["role"] == "assistant" and k > 0:
            cuts.append((k, chars))
        chars += len(m["content"])
    return (msgs, cuts) if cuts else None


def agent_prefixes(raw: str, rng: random.Random) -> list[dict]:
    """Cut AgentTrove trajectories before an assistant turn at a sampled prefix length. Prefixes end with a user turn
    (the task or terminal output); for each target the first of up to 200 unused trajectories whose longest fitting
    cut reaches 75% of the target is taken (else the one with the longest fitting cut), so long targets get long
    trajectories."""
    by_source = collections.defaultdict(list)
    for path in sorted(glob.glob(f"{raw}/agenttrove/data/*.parquet")):
        f = pq.ParquetFile(path)
        for rg in range(f.num_row_groups):
            table = f.read_row_group(rg, columns=["conversations", "original_source"]).to_pylist()
            for i, r in enumerate(table):
                src = r["original_source"] or "unknown"
                if src in AGENT_QUOTAS and r["conversations"]:
                    norm = _normalize(r["conversations"])
                    if norm:
                        by_source[src].append((f"{os.path.basename(path)}/{rg}/{i}", *norm))
    out = []
    for src, items in by_source.items():
        rng.shuffle(items)
        unused = list(range(len(items)))
        for _ in range(int(AGENT_QUOTAS[src] * 1.3)):
            draw, acc, target = rng.random(), 0.0, AGENT_LENGTHS[-1][1]
            for low, high, weight in AGENT_LENGTHS:
                acc += weight
                if draw < acc:
                    target = rng.randint(low, high)
                    break
            budget = target * CHARS_PER_TOKEN
            chosen, fallback = None, None
            for slot in range(min(200, len(unused))):
                _, _, cuts = items[unused[slot]]
                fit = None
                for k, chars in cuts:
                    if chars > budget:
                        break
                    fit = (k, chars)
                if fit is None:
                    continue
                if fit[1] >= 0.75 * budget:
                    chosen = (slot, fit)
                    break
                if fallback is None or fit[1] > fallback[1][1]:
                    fallback = (slot, fit)
            pick = chosen or fallback
            if pick is None:
                break
            slot, (k, chars) = pick
            key, msgs, _ = items[unused[slot]]
            unused[slot] = unused[-1]
            unused.pop()
            if chars < MIN_PROMPT_TOKENS["agent"] * CHARS_PER_TOKEN:
                continue
            out.append({"key": f"agent/{src}/{key}", "source": src, "messages": msgs[:k]})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="/home/tlwu/ubtree_nemochonk/raw_code")
    parser.add_argument("--out-dir", default="/home/tlwu/ubtree_nemochonk/prompts")
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    from nemochonk.data.chat import load_tokenizer

    tok = load_tokenizer()
    banned = eval_grams()
    print(f"eval 13-grams: {len(banned)}", flush=True)

    cp = load_cp(args.raw)
    instruct = load_instruct(args.raw)
    agent = agent_prefixes(args.raw, rng)
    print("loaded:", {"cp": len(cp), **{k: len(v) for k, v in instruct.items()}, "agent": len(agent)}, flush=True)

    # Candidates: (family, row with messages). Instruct families are oversampled before the filters.
    candidates = []
    rng.shuffle(cp)
    for r in cp[: int(QUOTAS["cp"] * 1.6)]:
        if rng.random() < 0.6:
            msgs = [{"role": "system", "content": LCB_SYSTEM},
                    {"role": "user", "content": f"### Question:\n{r['problem']}\n\n{LCB_FORMAT}"}]
            style = "lcb"
        else:
            msgs = [{"role": "user", "content": r["original"]}]
            style = "ocr"
        candidates.append(("cp", {"key": r["key"], "messages": msgs, "style": style, "source": r["source"],
                                  "difficulty": r["difficulty"], "problem": r["problem"]}))
    for family, rows in instruct.items():
        rng.shuffle(rows)
        candidates += [(family, r) for r in rows[: int(QUOTAS[family] * 1.6)]]
    candidates += [("agent", r) for r in agent]

    # Exact duplicates (same text) across families.
    unique, digests = [], set()
    for family, row in candidates:
        d = hashlib.md5(text_of(row["messages"]).encode()).hexdigest()
        if d not in digests:
            digests.add(d)
            unique.append((family, row))
    candidates = unique

    with mp.Pool(args.workers, initializer=_init_banned, initargs=(banned,)) as pool:
        dirty = pool.map(_contaminated, [check_text(r) for _, r in candidates], chunksize=64)

    # Already in the original mix: index up to 40 13-grams per non-agent candidate, scan the original prompts.
    global _INDEX
    index = collections.defaultdict(list)
    for c, (family, row) in enumerate(candidates):
        if family == "agent":
            continue
        grams = sorted(word_ngrams(check_text(row)))
        for gram in grams[:: max(1, len(grams) // 40)][:40]:
            index[gram].append(c)
    _INDEX = dict(index)
    with open(ORIGINAL_MIX) as f:
        lines = f.readlines()
    chunks = [lines[i : i + 500] for i in range(0, len(lines), 500)]
    with mp.Pool(args.workers) as pool:
        seen = set()
        for part in pool.imap_unordered(_seen_chunk, chunks):
            seen.update(part)
    print(f"candidates {len(candidates)}, contaminated {sum(dirty)}, already in the original mix {len(seen)}",
          flush=True)

    def render_text(messages):
        try:
            return tok.apply_chat_template(messages, tokenize=False, reasoning_effort="high")
        except Exception:  # noqa: BLE001  malformed conversation
            return None

    texts = [render_text(r["messages"]) for _, r in candidates]
    lengths = []
    for i in range(0, len(texts), 2000):  # lengths only, in batches (token id lists of long prefixes are large)
        batch = texts[i : i + 2000]
        ids = tok([t or "" for t in batch], add_special_tokens=False)["input_ids"]
        lengths += [len(x) if t is not None else -1 for t, x in zip(batch, ids)]
    del texts
    counts, dropped, kept = collections.Counter(), collections.Counter(), {"code": [], "agent": []}
    for c, ((family, row), n_tok, bad) in enumerate(zip(candidates, lengths, dirty)):
        kind = "cp" if family.startswith("cp") else "agent" if family == "agent" else "instruct"
        quota = AGENT_QUOTAS.get(row.get("source"), 0) if family == "agent" else QUOTAS[family]
        group = f"agent/{row['source']}" if family == "agent" else family
        if bad:
            dropped[f"{group}/contaminated"] += 1
            continue
        if c in seen:
            # Contest problems the original mix already holds are re-sampled up to a quota (more on-policy code
            # tokens); other families drop them.
            if family == "cp" and counts["cp_seen"] < QUOTAS["cp_seen"]:
                family = group = "cp_seen"
                quota = QUOTAS["cp_seen"]
            else:
                dropped[f"{group}/in_original_mix"] += 1
                continue
        if n_tok < 0:
            dropped[f"{group}/template"] += 1
            continue
        if not MIN_PROMPT_TOKENS[kind] <= n_tok <= MAX_PROMPT_TOKENS[kind]:
            dropped[f"{group}/length"] += 1
            continue
        if counts[group] >= quota:
            continue
        counts[group] += 1
        out = {"id": f"code2/{row['key']}", "mix": f"code2_{family}", "messages": row["messages"],
               "nemochonk_effort": pick(rng, EFFORTS[kind]), "max_new_tokens": MAX_NEW[kind],
               "prompt_tokens_est": n_tok}
        for extra in ("style", "source", "difficulty"):  # (the problem text stays out of the row)
            if extra in row:
                out[extra] = row[extra]
        kept["agent" if family == "agent" else "code"].append(out)
    os.makedirs(args.out_dir, exist_ok=True)
    for name, rows in kept.items():
        rng.shuffle(rows)
        with open(f"{args.out_dir}/{name}2.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        hist = collections.Counter(min(r["prompt_tokens_est"] // 8000, 6) for r in rows)
        print(f"wrote {len(rows)} prompts to {args.out_dir}/{name}2.jsonl; prompt tokens (8K buckets): "
              f"{ {f'{k * 8}-{k * 8 + 8}K': v for k, v in sorted(hist.items())} }")
    print("kept:", dict(counts))
    print("dropped:", dict(dropped))


if __name__ == "__main__":
    main()
