#!/bin/bash
# Phase-2 fine-tune of the published drafter (= ft_long step 1600) on coding + long-context agentic rollouts, with the
# fresh general-mix rows and half of the long-context set as replay. Fresh AdamW, WSD: warmup 2%, peak LR ${LR:-3e-4}, decay
# over the last 40% to 5%. GPU 3 runs another job.
set -euo pipefail
W=/home/tlwu/ubtree_nemochonk
OUT=${OUT:-$W/ckpt/ft_code2}
cd ~/git/ubtree
source ~/venvs/ubtree/bin/activate
export PYTHONPATH=$PWD:$PWD/training TMPDIR=/home/tlwu/tmp TORCHINDUCTOR_CACHE_DIR=/home/tlwu/.cache/torchinductor TRITON_DEFAULT_FP_FUSION=1
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,4,5,6,7}
torchrun --nproc-per-node 7 --master-port 29624 -m nemochonk.train_dflash2 \
    --init /data/models/NemoChonk-Nano-95B-A7B-DFlash2-B16 \
    --data $W/data/code2_packed $W/data/agent2_packed $W/data/general2_packed $W/data/long_half_packed --output "$OUT" \
    --epochs ${EPOCHS:-1.0} --lr ${LR:-3e-4} --warmup-ratio 0.02 --decay-ratio 0.4 --min-lr-ratio 0.05 \
    --grad-accum 4 --log-every 10 --save-every 200 --keep 8 --max-len 32768 ${EXTRA:-}
