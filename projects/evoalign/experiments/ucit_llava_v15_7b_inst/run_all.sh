#!/usr/bin/env bash
set -eu

export PYTHONPATH="$PWD/projects/evoalign:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

CONFIG=projects/evoalign/experiments/ucit_llava_v15_7b_inst/config.py
TRAIN_SCRIPT=projects/evoalign/scripts/train.sh
WORKDIR=${WORK_DIR:-work_dirs/evoalign/ucit_llava_v15_7b_inst}

# Stage numbers stay consecutive even when the dataset order changes.
NUM_TASKS=$(python gcltuner/tools/task_order.py "$CONFIG")
for ((stage=0; stage<NUM_TASKS; stage++)); do
    bash "$TRAIN_SCRIPT" "$stage" "$CONFIG" "$WORKDIR"
done

# Summarize the full evaluation matrix.
python gcltuner/tools/eval_cl.py --eval-dir "$WORKDIR/eval"
