#!/bin/bash
# After the long-context fine-tune: scratch lean export of the fine-tuned drafter, GenAI A/B vs step 8440 with the
# deployment settings, and teacher-forced checks on the standard datasets.  Usage: FT=<ckpt dir> bash scripts_post_ft.sh
set -uo pipefail
O=/data/models/NemoChonk-Nano-95B-7A7B-Preview-ONNX
W=/home/tlwu/ubtree_nemochonk
S=~/eval_work/onnx_nemochonk/scripts
D=$O/scratch_dflash2_ft_lean
rm -rf $D && cp -al $O/scratch_dflash2_fA_b16_lean $D
rm -f $D/dflash2.onnx $D/dflash2.onnx.data $D/genai_config.json $D/build_recipe.json $D/make_dflash2_package.py.txt
cp $O/scratch_dflash2_fA_b16_lean/genai_config.json $O/scratch_dflash2_fA_b16_lean/build_recipe.json $D/
cd ~/git/genai_nemochonk_tree/tools/python/nemochonk
PYTHONPATH=~/eval_work/py_ort_nemochonk LD_LIBRARY_PATH=~/cuda13.5/lib64:~/cudnn9.29/lib CUDA_VISIBLE_DEVICES=0 \
  ~/venvs/ubtree/bin/python make_dflash2_package.py --source $O/qmoe_mxfp4_int8_mtp --out $D --drafter "$FT" \
  --drafter-only --lm-head shared --codebook int8 2>&1 | tail -1
GPU=0 PKG=$D NAME=ft MODE=greedy bash $S/ft_compare.sh &
GPU=1 PKG=$O/scratch_dflash2_fA_b16_lean NAME=a8440 MODE=greedy bash $S/ft_compare.sh &
GPU=3 PKG=$D NAME=ft MODE=t1 bash $S/ft_compare.sh &
GPU=4 PKG=$O/scratch_dflash2_fA_b16_lean NAME=a8440 MODE=t1 bash $S/ft_compare.sh &
cd ~/git/ubtree
source ~/venvs/ubtree/bin/activate
export PYTHONPATH=$PWD:$PWD/training TMPDIR=/home/tlwu/tmp TORCHINDUCTOR_CACHE_DIR=/home/tlwu/.cache/torchinductor TRITON_DEFAULT_FP_FUSION=1
T=$W/reports/tf/post_ft; mkdir -p $T
CUDA_VISIBLE_DEVICES=5 python -m nemochonk.eval.tf_eval --drafter "$FT" --rollouts $W/eval/std_greedy.jsonl \
  --out $T/ft_std_greedy.json --simulate 1024 --no-trees > $T/ft_std_greedy.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 python -m nemochonk.eval.tf_eval --drafter /data/models/NemoChonk-Nano-95B-A7B-DFlash2-B16 \
  --rollouts $W/eval/std_greedy.jsonl --out $T/a8440_std_greedy.json --simulate 1024 --no-trees > $T/a8440_std_greedy.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 python -m nemochonk.eval.tf_eval --drafter "$FT" --rollouts $W/eval/rollouts_greedy.jsonl \
  --out $T/ft_speed_greedy.json --simulate 512 --no-trees > $T/ft_speed_greedy.log 2>&1 &
wait
echo ALL_DONE
