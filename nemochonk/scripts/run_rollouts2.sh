#!/usr/bin/env bash
# Training rollouts, workers 0-5 (GPUs 0,1,3,4,5,6) without MTP (512 concurrent requests); worker 6 runs on GPU 7.
source ~/venvs/vllm_nemochonk/bin/activate
export PYTHONPATH=/home/tlwu/git/ubtree TMPDIR=/home/tlwu/tmp
cd /home/tlwu/ubtree_nemochonk
GPUS=(0 1 3 4 5 6)
for w in "${!GPUS[@]}"; do
  g=${GPUS[$w]}
  CUDA_VISIBLE_DEVICES=$g python -m nemochonk.data.rollouts --prompts prompts/train_shuffled.jsonl \
    --out rollouts/train_w$w.jsonl --worker $w --num-workers 7 --sampling mix \
    --token-budget 52000000 --spec-tokens 0 --max-running 512 > logs/rollouts_w${w}b.log 2>&1 &
  sleep 15
done
wait
echo ALL_DONE
