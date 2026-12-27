"""The coding-weighted prompt set of the third stage: agent sessions, repository context, contest problems, coding questions."""
import collections, hashlib, json, multiprocessing as mp, random, sys
import pyarrow.parquet as pq
sys.path[:0] = ["/home/tlwu/git/ubtree_scratch", "/home/tlwu/git/ubtree_scratch/training"]
from muse.data.prompt_mix import word_ngrams
from nemochonk.data.code_mix import LCB_FORMAT, LCB_SYSTEM
W = "/home/tlwu/ubtree_qwen4_scratch"; R = W + "/raw_s3/"; P = W + "/prompts/"
key = lambda t: hashlib.md5(" ".join(t.split()).lower().encode()).hexdigest()  # noqa: E731
BAN = None
def text(r):
    return "\n".join(m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content")) for m in r["messages"]) if r.get("messages") else "\n".join(r["turns"])
def user_text(r):  # what identifies an agent prompt: not the system prompt that all sessions share
    return "\n".join(str(m.get("content")) for m in r["messages"] if m["role"] != "system") if r.get("messages") else "\n".join(r["turns"])
def hits(r): return len(set(word_ngrams(user_text(r))) & BAN)
def plain(c):
    if isinstance(c, str): return c
    out = []
    for p in c or []:
        if not isinstance(p, dict): out.append(str(p)); continue
        o = p.get("output"); out.append(p.get("text") or (str(o.get("value")) if isinstance(o, dict) else str(o or "")))
    return "\n".join(out)
def opencode(rng, quota):
    rows = []
    for s in ("general", "bash_only_tool", "agent_skills", "question_tool"):
        for line in open(R + f"opencode/{s}.jsonl"):
            if not line.endswith("}\n"): continue
            r = json.loads(line); msgs, sizes, total = [], [], 0
            tools = [{"type": "function", "function": {"name": t["id"], "description": t.get("description") or "", "parameters": {k: v for k, v in (t["inputSchema"].get("jsonSchema") or {}).items() if k != "$schema"}}}
                     for t in r.get("tools") or [] if t["id"] != "invalid" and isinstance(t.get("inputSchema"), dict)]
            total = len(json.dumps(tools)); cuts = []
            try:
                for m in r["messages"]:
                    if m["role"] == "assistant" and 6000 < total < 100000: cuts.append(len(msgs))
                    item = {"role": m["role"], "content": plain(m.get("content"))}
                    calls = m.get("tool_calls")
                    if calls:
                        item["tool_calls"] = [{"id": c.get("id"), "type": "function", "function": {"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"]) if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"]}} for c in calls]
                        total += len(json.dumps(item["tool_calls"]))
                    total += len(item["content"]); msgs.append(item)
            except (json.JSONDecodeError, KeyError, TypeError): continue
            if not cuts: continue
            cut = rng.choice(cuts)
            rows.append({"messages": msgs[:cut], "tools": tools, "source": f"opencode_{s}", "category": r.get("question_category"), "max_new_tokens": 6144})
    rng.shuffle(rows); return rows[: int(quota * 1.1)]
def rstar(rng, quota):
    t = pq.read_table(R + "rstar/synthetic_rl/data-00000-of-00001.parquet", columns=["question", "seed_source"]).to_pylist(); rng.shuffle(t); out = []
    for r in t[: int(quota * 1.3)]:
        q = r["question"].strip()
        if not 200 < len(q) < 12000: continue
        lcb = rng.random() < 0.6
        msgs = [{"role": "system", "content": LCB_SYSTEM}, {"role": "user", "content": f"### Question:\n{q}\n\n{LCB_FORMAT}"}] if lcb else [{"role": "user", "content": q + rng.choice(["", "\n\nWrite the solution in Python.", "\n\nSolve this in C++.", "\n\nExplain your approach, then give the code."])}]
        out.append({"messages": msgs, "source": "rstar", "category": r["seed_source"], "max_new_tokens": 8192})
    return out
def ling(rng, quota):
    out = []
    for f in ("00003", "00017"):
        for r in pq.read_table(R + f"ling/data/train_{f}_of_00026.parquet", columns=["messages", "languages"]).to_pylist()[::4]:
            m = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
            u = next((x["content"] for x in m if (x.get("role") or "").lower() in ("user", "human")), m[0].get("content") if m else None)
            if not u or not 20 < len(u) < 16000: continue
            if sum("\u4e00" <= c <= "\u9fff" for c in u) > 5 and rng.random() > 0.15: continue
            out.append({"turns": [u], "source": "ling_coder", "category": str(r["languages"])[:40], "max_new_tokens": 8192})
    rng.shuffle(out); return out[: int(quota * 1.1)]
def lines(path, mixes, quota, rng, cap=8192):
    rows = [json.loads(l) for l in open(path)]; rows = [r for r in rows if r["mix"] in mixes]; rng.shuffle(rows)
    for r in rows: r["max_new_tokens"] = min(int(r.get("max_new_tokens") or cap), cap)
    return rows[: int(quota * 1.35)]
if __name__ == "__main__":
    g = collections.Counter()
    for l in open("/home/tlwu/ubtree_muse/eval/prompts.jsonl"): g.update(set(word_ngrams(text(json.loads(l)))))
    BAN = {k for k, c in g.items() if c < 5}; used = set()
    for f in ("/home/tlwu/ubtree_muse/eval/prompts.jsonl", P + "dev.jsonl", P + "train_new.jsonl", P + "chat2.jsonl"):
        for l in open(f): used.add(key(user_text(json.loads(l))))
    done = {json.loads(l)["id"] for f in ("train", "train_tail") for l in open(f"/home/tlwu/ubtree_qwen4/rollouts/{f}.jsonl") if l.endswith("}\n")} | {json.loads(l)["id"] for l in open(P + "train_new.jsonl")}
    rng = random.Random(91)
    swe = [r for r in map(json.loads, (l for l in open("/home/tlwu/ubtree_muse/prompts/train.jsonl") if '"swe_smith"' in l)) if r["id"] not in done]
    S3 = P + "short3.jsonl"
    parts = {
        "opencode": (opencode(rng, 30000), 30000), "agent": (lines(P + "s3/agent2.jsonl", {"code2_agent"}, 17000, rng, 4096), 17000),
        "swe": (swe, 8000), "code_complete": (lines(P + "s3/long.jsonl", {"long_code_complete"}, 6500, rng, 4096), 6500),
        "code_fill": (lines(P + "s3/long.jsonl", {"long_code_fill"}, 4500, rng, 4096), 4500),
        "long_text": (lines(P + "s3/long.jsonl", {"long_best_answer", "long_book_continue", "long_book_sort"}, 2000, rng, 4096), 2000),
        "rstar": (rstar(rng, 20000), 20000), "codefeedback": (lines(P + "s3/code2.jsonl", {"code2_codefeedback"}, 10000, rng), 10000),
        "codex": (lines(P + "s3/code2.jsonl", {"code2_codex"}, 7000, rng, 6144), 7000), "magicoder": (lines(P + "s3/code2.jsonl", {"code2_magicoder"}, 4000, rng), 4000),
        "exercism": (lines(P + "s3/code2.jsonl", {"code2_exercism"}, 2000, rng), 2000), "sql": (lines(P + "s3/code2.jsonl", {"code2_sql"}, 1000, rng), 1000),
        "ling": (ling(rng, 10000), 10000), "nemotron_code": (lines(S3, {"nemotron_code"}, 11000, rng), 11000),
        "math": (lines(S3, {"nemotron_math"}, 4000, rng), 4000), "stem": (lines(S3, {"nemotron_stem"}, 5000, rng), 5000), "chat": (lines(S3, {"nemotron_chat"}, 4000, rng), 4000),
    }
    out = []
    with mp.Pool(32) as pool:
        for name, (rows, quota) in parts.items():
            fresh = []
            for r in rows:
                k = key(user_text(r))
                if k not in used: used.add(k); fresh.append(r)
            keep = [r for r, n in zip(fresh, pool.map(hits, fresh, chunksize=32)) if n < 3][:quota]
            for i, r in enumerate(keep): r["id"] = f"code3/{name}/{i:06d}"; r["mix"] = f"code3_{name}"
            chars = sorted(len(text(r)) + len(json.dumps(r.get("tools") or "")) for r in keep) or [0]
            print(f"{name:14s} candidates {len(rows):6d} new {len(fresh):6d} kept {len(keep):6d}  median chars {chars[len(chars)//2]}", flush=True); out += keep
    rng.shuffle(out)
    with open(P + "code3.jsonl", "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print("wrote", len(out))
