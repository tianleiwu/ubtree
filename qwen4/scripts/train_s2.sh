#!/usr/bin/env bash
# S2: joint UBTree training (B8 DFlash-2 backbone extended to B16 + DFlash-2-warm-started UBTree selector) on the
# Qwen4 rollout set with a frozen colocated BF16 target per rank.
#   bash qwen4/scripts/train_s2.sh <init_ckpt> <output_dir> <data_dir> [extra trainer args...]
set -euo pipefail
INIT=${1:?init checkpoint}
OUT=${2:?output dir}
DATA=${3:?packed data dir}
shift 3
source /home/tlwu/venvs/ubtree/bin/activate
cd /home/tlwu/git/ubtree
export PYTHONPATH=$PWD:$PWD/training
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export TRITON_DEFAULT_FP_FUSION=1
# Keep temp files and compile caches off /tmp (a shared tmpfs that can run out of inodes).
export TMPDIR=${TMPDIR:-$HOME/tmp} TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor}
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR"
NPROC=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
torchrun --standalone --nproc-per-node "$NPROC" -m qwen4.train_ubtree \
  --init "$INIT" --data "$DATA" --output "$OUT" \
  --lr-selector 2e-4 --lr-backbone ${LR_BACKBONE:-2e-5} --min-lr-ratio 0.1 --warmup-ratio 0.04 \
  --epochs 1 --grad-accum 4 --save-every 500 --keep 12 --log-every 20 --resume "$@"
