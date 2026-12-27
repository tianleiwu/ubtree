"""Merge the long / agentic / coding prompts with unanswered general prompts; hold out a dev split; re-check eval overlap."""
import collections, hashlib, json, multiprocessing as mp, random, sys
sys.path[:0] = ["/home/tlwu/git/ubtree", "/home/tlwu/git/ubtree/training"]
from muse.data.prompt_mix import word_ngrams
W = "/home/tlwu/ubtree_qwen4_scratch"; N = "/home/tlwu/ubtree_nemochonk/prompts"
def text(r):
    return "\n".join(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]) for m in r["messages"]) if r.get("messages") else "\n".join(r["turns"])
def grams_of(path):
    g = collections.Counter()
    for l in open(path):
        r = json.loads(l)
        for t in ([text(r)] if (r.get("messages") or r.get("turns")) else []): g.update(set(word_ngrams(t)))
    return g
BAN = None
def hits(line): return len(set(word_ngrams(text(json.loads(line)))) & BAN)
if __name__ == "__main__":
    g = grams_of("/home/tlwu/ubtree_muse/eval/prompts.jsonl")
    # 13-grams shared by many eval prompts are templates, not problem text
    BAN = {k for k, c in g.items() if c < 5}
    print("eval grams", len(g), "after template removal", len(BAN), flush=True)
    done = {json.loads(l)["id"] for f in ("train", "train_tail") for l in open(f"/home/tlwu/ubtree_qwen4/rollouts/{f}.jsonl") if l.endswith("}\n")}
    print("already answered", len(done), flush=True)
    sets = {"long": [l for l in open(f"{N}/long.jsonl")], "agent": [l for l in open(f"{N}/agent2.jsonl")],
            "code": [l for l in open(f"{N}/code2.jsonl")]}
    sets["general"] = [l for l in open("/home/tlwu/ubtree_muse/prompts/train.jsonl") if json.loads(l)["id"] not in done]
    rng = random.Random(7); out, dev = [], []
    with mp.Pool(24) as pool:
        for name, rows in sets.items():
            h = pool.map(hits, rows, chunksize=64)
            keep = [r for r, n in zip(rows, h) if n < 3]
            print(name, len(rows), "overlap>=3:", len(rows) - len(keep), flush=True)
            seen, uniq = set(), []
            for r in keep:
                i = json.loads(r)["id"]
                if i not in seen: seen.add(i); uniq.append(r)
            rng.shuffle(uniq)
            nd = {"long": 60, "agent": 40, "code": 60, "general": 40}[name]
            dev += [(name, r) for r in uniq[:nd]]
            sets[name] = uniq[nd:]
    # Interleave so that long + agent finish within the first ~65% of a run that may be stopped early.
    keyed = [(rng.random() * 0.65, r) for n in ("long", "agent") for r in sets[n]]
    keyed += [(rng.random(), r) for r in sets["code"]]
    general = sets["general"][:45000]
    keyed += [(rng.random(), r) for r in general]
    keyed.sort(key=lambda t: t[0])
    with open(f"{W}/prompts/train_new.jsonl", "w") as f: f.writelines(r for _, r in keyed)
    with open(f"{W}/prompts/dev.jsonl", "w") as f:
        for n, r in dev:
            d = json.loads(r); d["suite"] = f"dev_{n}"; d["max_new_tokens"] = min(int(d.get("max_new_tokens") or 4096), 8192); f.write(json.dumps(d) + "\n")
    print("train", len(keyed), "dev", len(dev), flush=True)
