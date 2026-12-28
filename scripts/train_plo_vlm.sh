#!/usr/bin/env bash
set -euo pipefail

# Train PLO-VLM (SOConditionAdapter) on MIT-States, UT-Zappos, or C-GQA
# Usage:
#   bash scripts/train_plo_vlm.sh mit-states 0
#   bash scripts/train_plo_vlm.sh ut-zappos 0
#   bash scripts/train_plo_vlm.sh cgqa 0

DATASET="${1:-mit-states}"
GPU_ID="${2:-0}"

case "${DATASET}" in
  mit-states)
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python train.py \
      --dataset mit-states --model PLO-VLM --use_adapter \
      --lr 1e-4 --epochs 10 --train_batch_size 26 --eval_batch_size 32 \
      --gradient_accumulation_steps 2 --att_obj_w 0.01 --seed 0 \
      --best_model_metric best_hm --save_path outputs/plo_vlm_mit-states
    ;;
  ut-zappos)
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python train.py \
      --dataset ut-zappos --model PLO-VLM --use_adapter \
      --lr 5e-4 --epochs 10 --train_batch_size 32 --eval_batch_size 32 \
      --gradient_accumulation_steps 2 --att_obj_w 0.01 --seed 2134 \
      --best_model_metric best_hm --save_path outputs/plo_vlm_ut-zappos
    ;;
  cgqa)
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python train.py \
      --dataset cgqa --model PLO-VLM --use_adapter \
      --lr 5e-5 --epochs 20 --train_batch_size 20 --eval_batch_size 32 \
      --gradient_accumulation_steps 1 --att_obj_w 0.01 --seed 0 \
      --best_model_metric best_hm --save_path outputs/plo_vlm_cgqa
    ;;
  *)
    echo "Unknown dataset: ${DATASET} (expected: mit-states | ut-zappos | cgqa)"
    exit 1
    ;;
esac
