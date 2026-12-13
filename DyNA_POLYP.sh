#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec "${PYTHON:-python}" POLYP/day-night-adaptation.py \
  --Source_Dataset "${SOURCE:-BKAI}" \
  --dataset_root "${DATASET_ROOT:-./data/Polyp}" \
  --model_root "${MODEL_ROOT:-./POLYP/models}" \
  --path_save_log "${LOG_ROOT:-./POLYP/logs}" \
  --path_save_result "${RESULT_ROOT:-./POLYP/results}" \
  "$@"
