#!/usr/bin/env bash
set -eu

STAGE=$1
CONFIG=$2
WORKDIR=$3
TASK_DIR="$WORKDIR/task$STAGE"
ROUTER="$WORKDIR/router/task$STAGE.pth"
export PYTHONPATH="$PWD/projects/evoalign:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
NGPUS=${#GPUS[@]}

if [[ -e "$TASK_DIR/final.pth" || -e "$TASK_DIR/last_checkpoint" ]]; then
    echo "Stage $STAGE already has a checkpoint. Choose a new WORK_DIR."
    exit 1
fi

OPTIONS=("model.stage=$STAGE" "model.router_path=$ROUTER")
if (( STAGE > 0 )); then
    PREVIOUS="$WORKDIR/task$((STAGE-1))/final.pth"
    test -s "$PREVIOUS" || { echo "Missing $PREVIOUS"; exit 1; }
    OPTIONS+=("model.previous_path=$PREVIOUS")
fi

# Reuse cached training features and replay previous Gaussian statistics.
python projects/evoalign/tools/train_router.py "$CONFIG" \
    --cur-task "$STAGE" --work-dir "$WORKDIR"

# Train only the current experts. The task hook exports all seen experts.
torchrun --nproc_per_node="$NGPUS" gcltuner/tools/train.py "$CONFIG" \
    --cur-task "$STAGE" --work-dir "$TASK_DIR" \
    --launcher pytorch --deepspeed deepspeed_zero2 --seed 42 \
    --cfg-options "${OPTIONS[@]}"

# Load the exported model once for all seen datasets.
test -s "$TASK_DIR/final.pth"
torchrun --nproc_per_node="$NGPUS" gcltuner/tools/test.py "$CONFIG" \
    --cur-task "$STAGE" --work-dir "$WORKDIR/eval/task$STAGE" \
    --checkpoint "$TASK_DIR/final.pth" --launcher pytorch \
    --cfg-options "model.stage=$STAGE" model.pretrained_pth=None
