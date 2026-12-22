#!/bin/bash
# Continue the pilot winner to the full 2-epoch WSD schedule on 7 GPUs.
# Usage: WINNER=B bash scripts_full.sh   (copies ckpt/pilot/$WINNER -> ckpt/full_$WINNER once, then resumes there)
set -euo pipefail
W=/home/tlwu/ubtree_nemochonk
X=${WINNER:?set WINNER=A|B|C}
OUT=$W/ckpt/full_$X
if [ ! -d "$OUT" ]; then cp -r $W/ckpt/pilot/$X "$OUT"; fi
cd ~/git/ubtree
source ~/venvs/ubtree/bin/activate
export PYTHONPATH=$PWD:$PWD/training TMPDIR=/home/tlwu/tmp TORCHINDUCTOR_CACHE_DIR=/home/tlwu/.cache/torchinductor TRITON_DEFAULT_FP_FUSION=1
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,3,4,5,6,7}
torchrun --nproc-per-node 7 --master-port 29621 -m nemochonk.train_dflash2 \
    --init $W/ckpt/init_$X --data $W/data/train_packed --output "$OUT" --epochs 2 \
    --grad-accum 4 --log-every 10 --save-every 500 --keep 8 --resume ${EXTRA:-}
