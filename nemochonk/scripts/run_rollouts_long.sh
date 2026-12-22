#!/usr/bin/env bash
# Long-context rollouts (prompts/long.jsonl, 1K-28K prompts, <= 4096 new tokens) on all 8 GPUs, no MTP.
source ~/venvs/vllm_nemochonk/bin/activate
export PYTHONPATH=/home/tlwu/git/ubtree TMPDIR=/home/tlwu/tmp
cd /home/tlwu/ubtree_nemochonk
GPUS=(${GPUS:-0 1 2 3 4 5 6 7})
for w in "${!GPUS[@]}"; do
  g=${GPUS[$w]}
  CUDA_VISIBLE_DEVICES=$g python -m nemochonk.data.rollouts --prompts prompts/long.jsonl \
    --out rollouts/long_w$w.jsonl --worker $w --num-workers ${#GPUS[@]} --sampling mix \
    --spec-tokens 0 --max-running 256 --max-new-tokens 4096 --max-prompt 28800 --max-model-len 33024 \
    --max-batched-tokens 32768 > logs/rollouts_long_w${w}.log 2>&1 &
  sleep 10
done
wait
echo ALL_DONE
