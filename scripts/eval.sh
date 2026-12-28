#!/usr/bin/env bash
set -euo pipefail

# Evaluate a trained PLO checkpoint in Closed-World or Open-World mode.
# Usage:
#   bash scripts/eval.sh <dataset> <model> <checkpoint> [gpu_id] [closed|open]

DATASET="${1:?Usage: bash scripts/eval.sh <dataset> <model> <checkpoint> [gpu_id] [closed|open]}"
MODEL="${2:?Specify model: PLO-VLM | PLO-LLM}"
CKPT="${3:?Specify checkpoint path}"
GPU_ID="${4:-0}"
MODE="${5:-closed}"

EXTRA_ARGS=()
if [[ "${MODE}" == "open" ]]; then
  EXTRA_ARGS+=(--open_world --threshold 0.4)
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" python eval.py \
  --dataset "${DATASET}" \
  --model "${MODEL}" \
  --use_adapter \
  --load_model "${CKPT}" \
  --save_path "outputs/eval_${MODEL}_${DATASET}_${MODE}" \
  "${EXTRA_ARGS[@]}"
