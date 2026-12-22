#!/bin/bash
# Data prep + A/B/C pilot (shared target pass) on 7 GPUs. Usage: bash scripts_pilot.sh {data|pilot}
set -euo pipefail
W=/home/tlwu/ubtree_nemochonk
cd ~/git/ubtree
source ~/venvs/ubtree/bin/activate
export PYTHONPATH=$PWD:$PWD/training TMPDIR=/home/tlwu/tmp TORCHINDUCTOR_CACHE_DIR=/home/tlwu/.cache/torchinductor TRITON_DEFAULT_FP_FUSION=1
case "$1" in
data)
  python -m nemochonk.data.filter --inputs $W/rollouts/train_w*.jsonl --out $W/rollouts/train_filtered.jsonl \
      --keep swe_smith=0.33 --dev-out $W/rollouts/dev.jsonl --dev-fraction 0.004
  python -m muse.data.pack --inputs $W/rollouts/train_filtered.jsonl --out $W/data/train_packed --max-len 32768
  python -m muse.data.pack --inputs $W/rollouts/dev.jsonl --out $W/data/dev_packed --max-len 32768
  ;;
pilot)
  export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,3,4,5,6,7}
  torchrun --nproc-per-node 7 --master-port 29620 -m nemochonk.train_dflash2 \
      --init $W/ckpt/init_A $W/ckpt/init_B $W/ckpt/init_C --names A B C \
      --data $W/data/train_packed --output $W/ckpt/pilot --epochs 2 --stop-step ${STOP:-800} \
      --grad-accum 4 --log-every 10 --save-every 200 --keep 4
  ;;
esac
