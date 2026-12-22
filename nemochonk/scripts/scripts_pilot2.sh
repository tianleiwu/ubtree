#!/bin/bash
# Pilot stage 2: continue A and B (shared target pass) from step 800 to STOP (default 1600).
set -euo pipefail
W=/home/tlwu/ubtree_nemochonk
cd ~/git/ubtree
source ~/venvs/ubtree/bin/activate
export PYTHONPATH=$PWD:$PWD/training TMPDIR=/home/tlwu/tmp TORCHINDUCTOR_CACHE_DIR=/home/tlwu/.cache/torchinductor TRITON_DEFAULT_FP_FUSION=1
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,3,4,5,6,7}
torchrun --nproc-per-node 7 --master-port 29622 -m nemochonk.train_dflash2 \
    --init $W/ckpt/init_A $W/ckpt/init_B --names A B \
    --data $W/data/train_packed --output $W/ckpt/pilot --epochs 2 --stop-step ${STOP:-1600} \
    --grad-accum 4 --log-every 10 --save-every 400 --keep 4 --resume
