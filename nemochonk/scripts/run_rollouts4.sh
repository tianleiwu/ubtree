#!/usr/bin/env bash
# Phase-2 rollouts: coding prompts (code2.jsonl) on GPUs 0, 1, 2, 4, AgentTrove long prefixes (agent2.jsonl) on GPUs
# 5-7 (GPU 3 runs another job).
source ~/venvs/vllm_nemochonk/bin/activate
export PYTHONPATH=/home/tlwu/git/ubtree TMPDIR=/home/tlwu/tmp
cd /home/tlwu/ubtree_nemochonk
pids=()
CODE_GPUS=(0 1 2 4)
for w in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=${CODE_GPUS[$w]} python -m nemochonk.data.rollouts --prompts prompts/code2.jsonl --out rollouts/code2_w$w.jsonl \
    --worker $w --num-workers 4 --sampling mix --spec-tokens 0 --max-running 512 > logs/rollouts_code2_w$w.log 2>&1 &
  pids+=($!); sleep 15
done
for w in 0 1 2; do
  g=$((w + 5))
  CUDA_VISIBLE_DEVICES=$g python -m nemochonk.data.rollouts --prompts prompts/agent2.jsonl --out rollouts/agent2_w$w.jsonl \
    --worker $w --num-workers 3 --sampling mix --spec-tokens 0 --max-running 192 --max-model-len 32768 \
    --max-prompt 28672 > logs/rollouts_agent2_w$w.log 2>&1 &
  pids+=($!); sleep 15
done
wait "${pids[@]}"
echo "$(date +%T) ALL_DONE"
