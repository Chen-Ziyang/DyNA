#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec "${PYTHON:-python}" OPTIC/day-night-adaptation.py \
  --Source_Dataset "${SOURCE:-RIM_ONE_r3}" \
  --dataset_root "${DATASET_ROOT:-./data/Fundus}" \
  --model_root "${MODEL_ROOT:-./OPTIC/models}" \
  --path_save_log "${LOG_ROOT:-./OPTIC/logs}" \
  --path_save_result "${RESULT_ROOT:-./OPTIC/results}" \
  "$@"
