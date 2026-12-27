"""New chat and general prompts for the second stage: nothing that was used before, nothing that overlaps the evaluation prompts."""
import collections, hashlib, json, multiprocessing as mp, random, sys
sys.path[:0] = ["/home/tlwu/git/ubtree", "/home/tlwu/git/ubtree/training"]
from muse.data.prompt_mix import nemotron, open_perfectblend, word_ngrams
W = "/home/tlwu/ubtree_qwen4_scratch"; RAW = "/home/tlwu/ubtree_muse/raw"
QUOTA = {"nemotron_chat": 55000, "open_perfectblend": 35000, "nemotron_stem": 8000, "nemotron_multilingual": 8000, "nemotron_math": 4000}
SKIP = ("meta-math", "MetaMath", "orca-math", "code", "Code", "Magicoder", "glaive")  # perfectblend: the mix has enough of these
key = lambda t: hashlib.md5(" ".join(t.split()).lower().encode()).hexdigest()  # noqa: E731
BAN = None
def text(r):
    return "\n".join(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]) for m in r["messages"]) if r.get("messages") else "\n".join(r["turns"])
def hits(r): return len(set(word_ngrams(text(r))) & BAN)
if __name__ == "__main__":
    g = collections.Counter()
    for l in open("/home/tlwu/ubtree_muse/eval/prompts.jsonl"): g.update(set(word_ngrams(text(json.loads(l)))))
    BAN = {k for k, c in g.items() if c < 5}
    used = set()
    for f in ("/home/tlwu/ubtree_muse/prompts/train.jsonl", "/home/tlwu/ubtree_muse/prompts/dev.jsonl", W + "/prompts/dev.jsonl", W + "/prompts/train_new.jsonl", "/home/tlwu/ubtree_muse/eval/prompts.jsonl"):
        for l in open(f): used.add(key(text(json.loads(l))))
    print("used", len(used), flush=True)
    rng = random.Random(31); out = []
    def multilingual():
        its = [nemotron(RAW, f"multilingual_{c}") for c in ("de", "es", "fr", "it", "ja")]
        for rows in zip(*its): yield from rows
    sources = {"nemotron_chat": nemotron(RAW, "chat"), "open_perfectblend": open_perfectblend(RAW), "nemotron_stem": nemotron(RAW, "stem"),
               "nemotron_multilingual": multilingual(), "nemotron_math": nemotron(RAW, "math")}
    with mp.Pool(24) as pool:
        for name, it in sources.items():
            pool_rows, cats, want = [], collections.Counter(), QUOTA[name]
            for r in it:
                if name == "open_perfectblend" and any(s in str(r["category"]) for s in SKIP): continue
                t = text(r)
                if len(t) > 24000 or key(t) in used: continue
                used.add(key(t)); pool_rows.append(r)
                if len(pool_rows) >= want * 8: break
            rng.shuffle(pool_rows); pool_rows = pool_rows[: int(want * 1.1)]
            keep = [r for r, n in zip(pool_rows, pool.map(hits, pool_rows, chunksize=64)) if n < 3][:want]
            for i, r in enumerate(keep):
                r.update(id=f"chat2/{name}/{i:06d}", mix=name, max_new_tokens=8192, effort="high"); cats[str(r["category"])] += 1
            out += keep; print(name, "pool", len(pool_rows), "kept", len(keep), cats.most_common(8), flush=True)
    rng.shuffle(out)
    with open(f"{W}/prompts/chat2.jsonl", "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print("wrote", len(out))
