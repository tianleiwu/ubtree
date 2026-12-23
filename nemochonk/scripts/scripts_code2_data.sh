#!/bin/bash
# Phase-2 data: coding + AgentTrove rollouts and the fresh general-mix rows -> filtered JSONL (+0.4% dev) -> packed sets.
set -euo pipefail
W=/home/tlwu/ubtree_nemochonk
cd ~/git/ubtree
source ~/venvs/ubtree/bin/activate
export PYTHONPATH=$PWD:$PWD/training TMPDIR=/home/tlwu/tmp
# Fresh general-mix rows: the lines of train2_w*.jsonl after the copied original train_w*.jsonl.
for w in 0 1 2 3 4 5 6; do
  n=$(wc -l < $W/rollouts/train_w$w.jsonl)
  tail -n +$((n + 1)) $W/rollouts/train2_w$w.jsonl > $W/rollouts/general2_w$w.jsonl
done
python -m nemochonk.data.filter --inputs $W/rollouts/code2_w*.jsonl $W/rollouts/code2b_w*.jsonl --out $W/rollouts/code2_filtered.jsonl \
    --dev-out $W/rollouts/code2_dev.jsonl --dev-fraction 0.004
python -m nemochonk.data.filter --inputs $W/rollouts/agent2_w*.jsonl --out $W/rollouts/agent2_filtered.jsonl --tail 1024 \
    --dev-out $W/rollouts/agent2_dev.jsonl --dev-fraction 0.004
python -m nemochonk.data.filter --inputs $W/rollouts/general2_w*.jsonl --out $W/rollouts/general2_filtered.jsonl \
    --keep swe_smith=0.33
for name in code2 agent2 general2; do
  python -m muse.data.pack --inputs $W/rollouts/${name}_filtered.jsonl --out $W/data/${name}_packed --max-len 32768
done
