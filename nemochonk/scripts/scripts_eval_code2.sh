#!/bin/bash
# Simulated greedy-run tokens/round (first 512 response tokens, no trees) for a drafter on the eval rollouts.
#   GPU=3 MODE=greedy|t1 SUITES="lcb_v6 ..." bash scripts_eval_code2.sh <drafter dir> <name>
set -uo pipefail
W=/home/tlwu/ubtree_nemochonk
D=$1; NAME=$2; MODE=${MODE:-greedy}
OUT=$W/reports/tf/code2
cd ~/git/ubtree
source ~/venvs/ubtree/bin/activate
export PYTHONPATH=$PWD:$PWD/training TMPDIR=/home/tlwu/tmp TORCHINDUCTOR_CACHE_DIR=/home/tlwu/.cache/torchinductor TRITON_DEFAULT_FP_FUSION=1
if [ -n "$(nvidia-smi -i ${GPU:-3} --query-compute-apps=pid --format=csv,noheader)" ]; then echo "gpu ${GPU:-3} busy"; exit 1; fi
CUDA_VISIBLE_DEVICES=${GPU:-3} python -m nemochonk.eval.tf_eval --drafter $D --rollouts $W/eval/rollouts_$MODE.jsonl \
  --out $OUT/${NAME}_$MODE.json --simulate 512 --no-trees ${SUITES:+--suites $SUITES} > $OUT/${NAME}_$MODE.log 2>&1
python3 -c "
import json; d = json.load(open('$OUT/${NAME}_$MODE.json'))
print('$NAME $MODE', {k: v.get('chain_b16_run') for k, v in sorted(d.items())})"
