#!/usr/bin/env bash
set -e

CONFIG=projects/lora/experiments/ucit_llava_v15_7b_pret/config.py
TRAIN_SCRIPT=projects/lora/scripts/train.sh
WORKDIR=${WORK_DIR:-work_dirs/lora/ucit_llava_v15_7b_pret}

# Stage numbers stay consecutive even when the dataset order changes.
NUM_TASKS=$(python gcltuner/tools/task_order.py "$CONFIG")
for ((stage=0; stage<NUM_TASKS; stage++)); do
    bash "$TRAIN_SCRIPT" "$stage" "$CONFIG" "$WORKDIR"
done

# Summarize the full evaluation matrix.
python gcltuner/tools/eval_cl.py --eval-dir "$WORKDIR/eval"
