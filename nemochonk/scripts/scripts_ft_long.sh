#!/bin/bash
# Long-context fine-tune of drafter A (step 8440 = /data/models/NemoChonk-Nano-95B-A7B-DFlash2-B16) on long-context
# rollouts + a 16K-sequence replay of the original mix. Fresh AdamW, WSD: warmup 2%, peak LR ${LR:-3e-4}, decay over
# the last 40% to 5%.
set -euo pipefail
W=/home/tlwu/ubtree_nemochonk
OUT=${OUT:-$W/ckpt/ft_long}
cd ~/git/ubtree
source ~/venvs/ubtree/bin/activate
export PYTHONPATH=$PWD:$PWD/training TMPDIR=/home/tlwu/tmp TORCHINDUCTOR_CACHE_DIR=/home/tlwu/.cache/torchinductor TRITON_DEFAULT_FP_FUSION=1
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,3,4,5,6,7}
torchrun --nproc-per-node 7 --master-port 29623 -m nemochonk.train_dflash2 \
    --init /data/models/NemoChonk-Nano-95B-A7B-DFlash2-B16 \
    --data $W/data/long_packed $W/data/replay16k --output "$OUT" --epochs ${EPOCHS:-1.5} \
    --lr ${LR:-3e-4} --warmup-ratio 0.02 --decay-ratio 0.4 --min-lr-ratio 0.05 \
    --grad-accum 4 --log-every 10 --save-every 200 --keep 8 --max-len 32768 ${EXTRA:-}
