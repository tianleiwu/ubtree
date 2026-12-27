"""New coding and long prompts with the builders of the coding set, another seed and other quotas: build_s3_sources.py code|long"""
import sys
which = sys.argv[1]; OUT = "/home/tlwu/ubtree_qwen4_scratch/prompts/s3"
if which == "code":
    import nemochonk.data.code_mix as m
    m.QUOTAS = {"cp": 20000, "cp_seen": 0, "exercism": 6000, "sql": 6000, "codefeedback": 45000, "magicoder": 14000, "codex": 28000}
    m.AGENT_QUOTAS = {k: int(v * (2 if k not in ("Qasper", "taskmaster", "puzzles", "Self-Instruct Naive", "stack_exchange") else 0.7)) for k, v in m.AGENT_QUOTAS.items()}
    sys.argv = ["code_mix", "--out-dir", OUT, "--seed", "777", "--workers", "40"]
else:
    import nemochonk.data.long_mix as m
    print("quotas were", m.QUOTAS, flush=True)
    m.QUOTAS = {k: {"code_complete": 7000, "code_fill": 5000, "best_answer": 1500, "book_continue": 1000, "book_sort": 500}.get(k, 0) for k in m.QUOTAS}
    sys.argv = ["long_mix", "--out", OUT + "/long.jsonl", "--seed", "778", "--workers", "40"]
m.main()
