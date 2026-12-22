#!/bin/bash
# Long-context rollouts -> filtered JSONL (+0.4% dev) -> packed training set.
set -euo pipefail
W=/home/tlwu/ubtree_nemochonk
cd ~/git/ubtree
source ~/venvs/ubtree/bin/activate
export PYTHONPATH=$PWD:$PWD/training TMPDIR=/home/tlwu/tmp
python -m nemochonk.data.filter --inputs $W/rollouts/long_w*.jsonl --out $W/rollouts/long_filtered.jsonl \
    --tail 1024 --dev-out $W/rollouts/long_dev.jsonl --dev-fraction 0.004
python -m muse.data.pack --inputs $W/rollouts/long_filtered.jsonl --out $W/data/long_packed --max-len 32768
