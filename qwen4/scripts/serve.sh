#!/usr/bin/env bash
# One SGLang server for Qwen4-35B-A3B (BF16, PLE n-gram table in pinned host memory) on one GPU.
#   serve.sh <gpu> <port> <ar|dflash2> [extra sglang args...]
# dflash2 = the official drafter at its default block 8 (7 draft tokens), BF16 draft KV cache.
set -euo pipefail
GPU=$1
PORT=$2
MODE=$3
shift 3
source /home/tlwu/venvs/ubtree/bin/activate
TARGET=${QWEN4_TARGET_PATH:-/data/models/Qwen4-35B-A3B}
DRAFT=${QWEN4_DRAFT_PATH:-/data/models/Qwen4-35B-A3B-Dflash2}
ARGS=(
  --model-path "$TARGET" --trust-remote-code --tp-size 1
  --host 127.0.0.1 --port "$PORT" --random-seed 42
  --disable-radix-cache
)
if [ "$MODE" = dflash2 ]; then
  ARGS+=(
    --speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT"
    --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16
  )
fi
export CUDA_VISIBLE_DEVICES=$GPU
exec python -m sglang.launch_server "${ARGS[@]}" "$@"
