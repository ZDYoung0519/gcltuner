#!/usr/bin/env bash
set -eu

CONFIG=${CONFIG:-projects/evoalign/experiments/ucit_vicuna_v15_7b/config.py}
export PYTHONPATH="$PWD/projects/evoalign:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

WORK_DIR=${WORK_DIR:-work_dirs/evoalign_router/$(basename "$(dirname "$CONFIG")")/$(date +%Y%m%d_%H%M%S)}
python -u projects/evoalign/tools/train_router.py "$CONFIG" --work-dir "$WORK_DIR" "$@"
