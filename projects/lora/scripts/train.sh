#!/usr/bin/env bash
set -eu

TASKID=$1
CONFIG=$2
WORKDIR=$3

# Prefer the LoRA project's PEFT over the repository-wide copy.
export PYTHONPATH="$PWD/projects/lora:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
NGPUS=${#GPUS[@]}

if [[ -e "$WORKDIR/task$TASKID/last_checkpoint" ]]; then
    echo "Task $TASKID already has a checkpoint. Skip it or choose a new WORK_DIR." >&2
    exit 1
fi

# Task 0 uses the initialization in config.py.
CFG_OPTIONS=()
if (( TASKID > 0 )); then
    LASTCKPT=$(cat "$WORKDIR/task$((TASKID-1))/last_checkpoint")
    CFG_OPTIONS=(--cfg-options "model.pretrained_pth=$LASTCKPT")
fi

# Train the current task.
torchrun --nproc_per_node="$NGPUS" gcltuner/tools/train.py \
    "$CONFIG" \
    --cur-task "$TASKID" \
    --work-dir "$WORKDIR/task$TASKID" \
    --launcher pytorch \
    --deepspeed deepspeed_zero2 \
    --seed 42 \
    "${CFG_OPTIONS[@]}"

# Load the trained checkpoint once for all seen tasks.
CKPT=$(cat "$WORKDIR/task$TASKID/last_checkpoint")
torchrun --nproc_per_node="$NGPUS" gcltuner/tools/test.py \
    "$CONFIG" \
    --cur-task "$TASKID" \
    --checkpoint "$CKPT" \
    --work-dir "$WORKDIR/eval/task$TASKID" \
    --launcher pytorch
