#!/usr/bin/env bash
# S2: joint UBTree training (DFlash-2 backbone + DFlash-2-warm-started UBTree selector) on the full Muse
# rollout set. GPUs 1-7 train; GPU 0 stays free for checkpoint evaluation.
#   bash muse/scripts/train_s2.sh <init_ckpt> <output_dir> [extra trainer args...]
set -euo pipefail
INIT=${1:?init checkpoint}
OUT=${2:?output dir}
shift 2
R=/home/tlwu/ubtree_muse
source /home/tlwu/venvs/ubtree/bin/activate
cd /home/tlwu/git/ubtree
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1,2,3,4,5,6,7}
export TRITON_DEFAULT_FP_FUSION=1
NPROC=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
torchrun --standalone --nproc-per-node "$NPROC" -m muse.train_ubtree \
  --init "$INIT" --data "$R/data/train_packed" --output "$OUT" \
  --lr-selector 2e-4 --lr-backbone 2e-5 --min-lr-ratio 0.1 --warmup-ratio 0.04 \
  --epochs 1 --grad-accum 4 --save-every 1000 --keep 8 --log-every 20 --resume "$@"
