#!/bin/bash
# Phase-3: UBTree selector fine-tune from the v2 drafter, paired with a control that keeps DFlash 2's selector. Both share
# every target pass, batch and anchor set.  STEPS=<total> [EXTRA="--stop-step 30"] OUT=<dir> bash scripts_ft_ubtree.sh
set -euo pipefail
W=/home/tlwu/ubtree_nemochonk; OUT=${OUT:-$W/ckpt/ft_ubtree}
cd ~/git/ubtree; source ~/venvs/ubtree/bin/activate
export PYTHONPATH=$PWD:$PWD/training TMPDIR=/home/tlwu/tmp TORCHINDUCTOR_CACHE_DIR=/home/tlwu/.cache/torchinductor TRITON_DEFAULT_FP_FUSION=1
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6}; N=$(tr ',' '\n' <<< $CUDA_VISIBLE_DEVICES | wc -l)
torchrun --nproc-per-node $N --master-port 29631 -m nemochonk.train_dflash2 \
    --init $W/ckpt/init_ubtree /data/models/NemoChonk-Nano-95B-A7B-DFlash2-B16-v2 --names ubtree dflash2 \
    --data $W/data/code2_packed $W/data/agent2_packed $W/data/general2_packed $W/data/long_half_packed --output "$OUT" \
    --max-steps $STEPS --lr 3e-4 --lr-selector 6e-4 --warmup-ratio 0.02 --decay-ratio 0.4 --min-lr-ratio 0.05 \
    --grad-accum 4 --log-every 10 --save-every 400 --keep 4 --max-len 32768 --seed 43 ${EXTRA:-}
