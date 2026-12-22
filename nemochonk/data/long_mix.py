"""Build a decontaminated long-context prompt set for NemoChonk drafter fine-tuning (on-policy rollouts follow).

The SPEED-Bench throughput suites (1K-100K contexts) are long-context tasks the original prompt mix barely covered:
book continuation, ordering shuffled book sections, repository-context code completion, filling missing code lines,
picking the most helpful of many answers, plus long dialogues. This builder makes the same kinds of tasks from
*different* sources and with its own instructions, and adds generic long-document instructions:

  book_continue / book_sort       PG-19 train books (emozilla/pg19 shards)
  code_complete / code_fill       RepoBench v1.1 Python + Java (cross-file context snippets + current file)
  best_answer                     StackExchange threads (HuggingFaceH4/stack-exchange-preferences) + distractor answers
  longalign / longalpaca          THUDM/LongAlign-10k and Yukang/LongAlpaca-12k user prompts (<= the length cap)

Prompt lengths follow a 1K-28K token mixture (prompt + 4K new tokens fit the 32K training length). Decontamination
against SPEED-Bench v1.1 / LCB v6 (word 13-grams, >= 3 shared): whole books and whole repositories that overlap any eval
prompt are excluded (SPEED-Bench's throughput split draws on PG-19 books and RepoBench-style repositories), then every
built prompt is checked again.

  python -m nemochonk.data.long_mix --raw ~/ubtree_nemochonk/raw_long --out ~/ubtree_nemochonk/prompts/long.jsonl
"""

from __future__ import annotations

import argparse
import ast
import collections
import glob
import html
import json
import multiprocessing as mp
import os
import random
import re

import pyarrow.parquet as pq

from muse.data.prompt_mix import NGRAM, word_ngrams  # noqa: F401  (same 13-gram rule as the original mix)

EVAL_PROMPTS = "/home/tlwu/ubtree_muse/eval/prompts.jsonl"
MAX_PROMPT_TOKENS = 28000
# (low, high, weight) token buckets for the target prompt length.
LENGTH_BUCKETS = ((800, 1500, 0.10), (1500, 3000, 0.15), (3000, 6000, 0.15), (6000, 12000, 0.20),
                  (12000, 20000, 0.20), (20000, MAX_PROMPT_TOKENS - 500, 0.20))
EFFORTS = (("high", 0.70), ("max", 0.15), ("low", 0.15))
QUOTAS = {"book_continue": 3000, "book_sort": 1500, "code_complete": 2500, "code_fill": 1000, "best_answer": 2500,
          "longalign": 2500, "longalpaca": 1000}

BOOK_CONTINUE = (
    "Continue the following book in the same voice, style and tone. Pick up exactly where the text stops and write "
    "the next part of the story.",
    "Below is the text of a book. Write the next section, keeping the characters, setting and writing style "
    "consistent with what came before.",
    "You are an experienced novelist. Read the book excerpt below carefully, then continue it with several new "
    "paragraphs that a reader could not tell apart from the original author's work.",
    "Here is a long passage from a book. Your task: extend it. Stay faithful to its plot, its tone and its prose "
    "style, and keep the story moving forward.",
)
BOOK_SORT = (
    "The numbered sections below come from a single book, but they have been shuffled. Work out their original "
    "order. Briefly justify the key transitions, then give the final order as a comma-separated list of section "
    "numbers.",
    "Several consecutive passages of a book are listed below in random order. Reconstruct the order in which they "
    "appear in the book and explain the clues you used. End with the ordering, e.g. 3, 1, 4, 2.",
)
CODE_COMPLETE = (
    "Below are files from a software repository, followed by an unfinished file. Using the repository context, "
    "write the next line of code of the unfinished file and explain what it does.",
    "Complete the code. The context contains other files of the same project; the last file is cut off. Continue it "
    "with the next few lines of code that the author most likely wrote, then briefly explain them.",
    "You are a code-completion assistant. Study the repository files provided, then predict the code that comes "
    "next in the final, truncated file. Output the code first and a short explanation after it.",
)
CODE_FILL = (
    "Some lines of the last file below were replaced by <MISSING_LINE> markers. Using the repository context, "
    "restore each missing line. List the restored lines in order, each as a code block followed by a one-sentence "
    "explanation.",
    "Fill in the blanks: every <MISSING_LINE> marker in the final file stands for exactly one line of code. Use the "
    "other files for reference and output each recovered line in order together with a short justification.",
)
BEST_ANSWER = (
    "Below is a question from a Q&A site followed by candidate answers, labeled Answer 1 to Answer {n}. Some of them "
    "were written for other questions. Decide which answer helps the asker most and explain why; then say briefly "
    "why each other answer is less helpful.",
    "Read the question and all {n} candidate answers. Identify the single most helpful answer to this question, "
    "justify the choice, and give a one-line reason for rejecting every other answer.",
)


def sample_length(rng: random.Random) -> int:
    draw, acc = rng.random(), 0.0
    for low, high, weight in LENGTH_BUCKETS:
        acc += weight
        if draw < acc:
            return rng.randint(low, high)
    return rng.randint(LENGTH_BUCKETS[-1][0], LENGTH_BUCKETS[-1][1])


def sample_effort(rng: random.Random) -> str:
    draw, acc = rng.random(), 0.0
    for effort, weight in EFFORTS:
        acc += weight
        if draw < acc:
            return effort
    return EFFORTS[-1][0]


# ---------------------------------------------------------------------------------------------- sources


def load_books(raw: str, min_chars: int = 60000) -> list[str]:
    books = []
    for path in sorted(glob.glob(f"{raw}/pg19/**/*.parquet", recursive=True)):
        for text in pq.read_table(path, columns=["text"]).column("text").to_pylist():
            if text and len(text) >= min_chars:
                books.append(text)
    return books


def paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def book_excerpt(rng: random.Random, books: list[str], chars: int) -> str | None:
    book = rng.choice(books)
    if len(book) < chars + 2000:
        return None
    start = 0 if rng.random() < 0.4 else rng.randint(0, len(book) - chars - 1)
    if start:
        cut = book.find("\n\n", start)
        start = cut + 2 if 0 <= cut < start + 5000 else start
    return book[start:start + chars].rstrip()


def make_book_continue(rng, books, target):
    text = book_excerpt(rng, books, int(target * 4.1))
    if text is None:
        return None
    instruction = rng.choice(BOOK_CONTINUE)
    tail = rng.choice(("", "\n\nNow continue the book.", "\n\nContinue from here."))
    return f"{instruction}\n\nBOOK TEXT:\n\n{text}{tail}"


def make_book_sort(rng, books, target):
    text = book_excerpt(rng, books, int(target * 4.1))
    if text is None:
        return None
    paras = paragraphs(text)
    k = rng.randint(4, 12)
    if len(paras) < 2 * k:
        return None
    bounds = sorted(rng.sample(range(1, len(paras)), k - 1))
    sections = ["\n\n".join(paras[a:b]) for a, b in zip([0] + bounds, bounds + [len(paras)])]
    order = list(range(k))
    rng.shuffle(order)
    body = "\n\n".join(f"[Section {i + 1}]\n{sections[j]}" for i, j in enumerate(order))
    return f"{rng.choice(BOOK_SORT)}\n\n{body}\n\nWhat is the original order of the sections?"


def load_repobench(raw: str) -> list[dict]:
    rows = []
    for lang in ("python", "java"):
        for path in sorted(glob.glob(f"{raw}/repobench_{lang}/**/*.parquet", recursive=True)):
            cols = ["repo_name", "file_path", "context", "import_statement", "cropped_code", "all_code", "level"]
            for row in pq.read_table(path, columns=cols).to_pylist():
                row["lang"] = lang
                rows.append(row)
    return rows


def _context(row) -> list[dict]:
    ctx = row["context"]
    if isinstance(ctx, str):
        try:
            ctx = ast.literal_eval(ctx)
        except (ValueError, SyntaxError):
            return []
    return [c for c in ctx if isinstance(c, dict) and c.get("snippet")]


def repo_context(rng, rows_by_repo, row, budget_chars: int) -> str:
    """Context files of the sample, then snippets/files of other samples of the same repo, up to the budget."""
    parts, used, seen = [], 0, set()
    pool = _context(row)
    others = rows_by_repo.get(row["repo_name"], [])
    for other in rng.sample(others, min(len(others), 40)):
        if other is not row:
            pool += _context(other)
            if other["file_path"] != row["file_path"] and other.get("all_code"):
                pool.append({"path": other["file_path"], "snippet": other["all_code"]})
    for item in pool:
        key = (item.get("path"), item["snippet"][:200])
        if key in seen:
            continue
        seen.add(key)
        block = f"# File: {item.get('path', 'unknown')}\n{item['snippet'].rstrip()}\n"
        if used + len(block) > budget_chars:
            continue
        parts.append(block)
        used += len(block)
    rng.shuffle(parts)
    return "\n".join(parts)


def make_code_complete(rng, code, target):
    rows, by_repo = code
    row = rng.choice(rows)
    current = f"{row['import_statement'].rstrip()}\n\n{row['cropped_code'].rstrip()}"
    budget = int(target * 3.4) - len(current)
    if budget < 0:
        current = current[-int(target * 3.4):]
        budget = 0
    ctx = repo_context(rng, by_repo, row, budget)
    fence = "python" if row["lang"] == "python" else "java"
    return (f"{rng.choice(CODE_COMPLETE)}\n\nRepository: {row['repo_name']}\n\n{ctx}\n"
            f"# Unfinished file: {row['file_path']}\n```{fence}\n{current}\n```")


def make_code_fill(rng, code, target):
    rows, by_repo = code
    row = rng.choice(rows)
    lines = (row.get("all_code") or "").split("\n")
    candidates = [i for i, line in enumerate(lines) if len(line.strip()) > 12 and not line.strip().startswith(("#", "//", "*", "/*"))]
    if len(lines) < 30 or len(candidates) < 8:
        return None
    picks = sorted(rng.sample(candidates, rng.randint(3, 8)))
    for i in picks:
        indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
        lines[i] = f"{indent}<MISSING_LINE>"
    current = "\n".join(lines)
    if len(current) > int(target * 3.4):
        return None
    ctx = repo_context(rng, by_repo, row, int(target * 3.4) - len(current))
    fence = "python" if row["lang"] == "python" else "java"
    return (f"{rng.choice(CODE_FILL)}\n\nRepository: {row['repo_name']}\n\n{ctx}\n"
            f"# File with missing lines: {row['file_path']}\n```{fence}\n{current}\n```")


_TAG = re.compile(r"<[^>]+>")


def strip_html(text: str) -> str:
    text = re.sub(r"<pre[^>]*><code>", "\n```\n", text)
    text = text.replace("</code></pre>", "\n```\n")
    text = re.sub(r"</?(p|br|li|ul|ol|h\d|blockquote)[^>]*>", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", html.unescape(_TAG.sub("", text))).strip()


def load_threads(raw: str) -> dict[str, list[dict]]:
    by_site = collections.defaultdict(list)
    for path in sorted(glob.glob(f"{raw}/stackexchange/**/*.parquet", recursive=True)):
        site = path.split("/data/")[1].split("/")[0]
        for row in pq.read_table(path, columns=["question", "answers"]).to_pylist():
            answers = row["answers"]
            if isinstance(answers, str):
                try:
                    answers = ast.literal_eval(answers)
                except (ValueError, SyntaxError):
                    continue
            if len(answers) >= 3:
                by_site[site].append({"question": row["question"], "answers": [a["text"] for a in answers]})
    return by_site


def make_best_answer(rng, threads, target):
    site = rng.choice(list(threads))
    pool = threads[site]
    main = rng.choice(pool)
    answers = [strip_html(a) for a in main["answers"]][:10]
    budget = int(target * 3.9) - len(strip_html(main["question"])) - sum(len(a) for a in answers)
    while budget > 400:
        other = rng.choice(pool)
        if other is main:
            continue
        extra = strip_html(rng.choice(other["answers"]))
        if len(extra) > budget:
            break
        answers.append(extra)
        budget -= len(extra) + 20
    rng.shuffle(answers)
    n = len(answers)
    body = "\n\n".join(f"Answer {i + 1}:\n{a}" for i, a in enumerate(answers))
    return (f"{rng.choice(BEST_ANSWER).format(n=n)}\n\nQUESTION:\n{strip_html(main['question'])}\n\n"
            f"CANDIDATE ANSWERS:\n\n{body}\n\nWhich answer is the most helpful?")


def load_longalign(raw: str) -> list[str]:
    out = []
    with open(f"{raw}/longalign/long.jsonl") as f:
        for line in f:
            msgs = json.loads(line)["messages"]
            if msgs and msgs[0]["role"] == "user":
                out.append(msgs[0]["content"])
    return out


def load_longalpaca(raw: str) -> list[str]:
    return [r["instruction"] for r in json.load(open(f"{raw}/longalpaca/LongAlpaca-12k.json")) if len(r["instruction"]) > 4000]


# ---------------------------------------------------------------------------------------------- filters

_BANNED: set[int] = set()


def _init_banned(path: str) -> None:
    global _BANNED
    grams: set[int] = set()
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            turns = row["turns"]
            if isinstance(turns, str):
                turns = json.loads(turns)
            for turn in turns:
                grams |= word_ngrams(turn)
    _BANNED = grams


def _contaminated(text: str) -> bool:
    return len(word_ngrams(text) & _BANNED) >= 3


def _contaminated_long(text: str, piece: int = 200000) -> bool:
    """Whole-source check (a book or a repository's files), in pieces to bound memory."""
    hits = 0
    for start in range(0, len(text), piece):
        hits += len(word_ngrams(text[max(0, start - 200):start + piece]) & _BANNED)
        if hits >= 3:
            return True
    return False

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="/home/tlwu/ubtree_nemochonk/raw_long")
    parser.add_argument("--out", default="/home/tlwu/ubtree_nemochonk/prompts/long.jsonl")
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    from nemochonk.data.chat import load_tokenizer

    tok = load_tokenizer()
    pool = mp.Pool(args.workers, initializer=_init_banned, initargs=(EVAL_PROMPTS,))
    books = load_books(args.raw)
    dirty_books = pool.map(_contaminated_long, books, chunksize=4)
    print(f"books: {sum(dirty_books)} of {len(books)} overlap the eval prompts and are excluded", flush=True)
    books = [b for b, bad in zip(books, dirty_books) if not bad]
    code_rows = load_repobench(args.raw)
    by_repo = collections.defaultdict(list)
    for row in code_rows:
        by_repo[row["repo_name"]].append(row)
    repo_names = list(by_repo)
    repo_texts = ["\n".join([r.get("all_code") or "" for r in by_repo[name]] +
                             [c["snippet"] for r in by_repo[name] for c in _context(r)]) for name in repo_names]
    dirty_repos = {name for name, bad in zip(repo_names, pool.map(_contaminated_long, repo_texts, chunksize=4)) if bad}
    print(f"repos: {len(dirty_repos)} of {len(repo_names)} overlap the eval prompts and are excluded", flush=True)
    code_rows = [r for r in code_rows if r["repo_name"] not in dirty_repos]
    by_repo = {name: rows for name, rows in by_repo.items() if name not in dirty_repos}
    threads = load_threads(args.raw)
    longalign, longalpaca = load_longalign(args.raw), load_longalpaca(args.raw)
    print(f"books {len(books)}, repobench {len(code_rows)} ({len(by_repo)} repos), sites {len(threads)} "
          f"({sum(len(v) for v in threads.values())} threads), longalign {len(longalign)}, longalpaca {len(longalpaca)}",
          flush=True)

    makers = {
        "book_continue": lambda r, t: make_book_continue(r, books, t),
        "book_sort": lambda r, t: make_book_sort(r, books, t),
        "code_complete": lambda r, t: make_code_complete(r, (code_rows, by_repo), t),
        "code_fill": lambda r, t: make_code_fill(r, (code_rows, by_repo), t),
        "best_answer": lambda r, t: make_best_answer(r, threads, t),
    }
    candidates: list[tuple[str, str]] = []
    for family, maker in makers.items():
        made = 0
        tries = 0
        while made < int(QUOTAS[family] * 1.25) and tries < QUOTAS[family] * 6:
            tries += 1
            text = maker(rng, sample_length(rng))
            if text:
                candidates.append((family, text))
                made += 1
    for family, texts in (("longalign", longalign), ("longalpaca", longalpaca)):
        rng.shuffle(texts)
        candidates += [(family, t) for t in texts[: int(QUOTAS[family] * 2.0)]]
    print(f"candidates {len(candidates)}", flush=True)

    texts = [t for _, t in candidates]
    lengths = [len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"]]
    dirty = pool.map(_contaminated, texts, chunksize=16)
    pool.close()
    counts = collections.Counter()
    dropped = collections.Counter()
    kept = []
    for (family, text), n_tok, bad in zip(candidates, lengths, dirty):
        if bad:
            dropped[f"{family}/contaminated"] += 1
            continue
        if n_tok > MAX_PROMPT_TOKENS or n_tok < 600:
            dropped[f"{family}/length"] += 1
            continue
        if counts[family] >= QUOTAS[family]:
            continue
        counts[family] += 1
        kept.append((family, text, n_tok))
    rng.shuffle(kept)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    hist = collections.Counter()
    with open(args.out, "w", encoding="utf-8") as out:
        for index, (family, text, n_tok) in enumerate(kept):
            hist[min(n_tok // 4000, 7)] += 1
            out.write(json.dumps({
                "id": f"long/{family}/{index:06d}", "mix": f"long_{family}",
                "messages": [{"role": "user", "content": text}],
                "nemochonk_effort": sample_effort(rng), "max_new_tokens": args.max_new_tokens,
                "prompt_tokens_est": n_tok,
            }, ensure_ascii=False) + "\n")
    print("kept per family:", dict(counts))
    print("dropped:", dict(dropped))
    print("prompt tokens histogram (4K buckets):", {f"{k * 4}-{k * 4 + 4}K": v for k, v in sorted(hist.items())})
    print(f"wrote {len(kept)} prompts to {args.out}")


if __name__ == "__main__":
    main()
