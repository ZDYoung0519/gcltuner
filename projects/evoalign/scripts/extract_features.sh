#!/usr/bin/env bash
set -eu

CONFIG=${CONFIG:-projects/evoalign/experiments/ucit_vicuna_v15_7b/config.py}
export PYTHONPATH="$PWD/projects/evoalign:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python -u projects/evoalign/tools/extract_clip_features.py "$CONFIG" "$@"
