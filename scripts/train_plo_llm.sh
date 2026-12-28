#!/usr/bin/env bash
set -euo pipefail

# Train PLO-LLM (LLMSOSPAdapter) on MIT-States, UT-Zappos, or C-GQA
# Usage:
#   bash scripts/train_plo_llm.sh mit-states 0
#   bash scripts/train_plo_llm.sh ut-zappos 0
#   bash scripts/train_plo_llm.sh cgqa 0

DATASET="${1:-mit-states}"
GPU_ID="${2:-0}"

case "${DATASET}" in
  mit-states)
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python train.py \
      --dataset mit-states --model PLO-LLM --use_adapter \
      --lr 1e-4 --epochs 20 --train_batch_size 32 --eval_batch_size 32 \
      --gradient_accumulation_steps 2 --level 4 --lamda 0.7 --llm_w 1.0 \
      --tau 1.0 --label_smooth --ls_e 0.5 --seed 0 \
      --best_model_metric best_hm --save_path outputs/plo_llm_mit-states
    ;;
  ut-zappos)
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python train.py \
      --dataset ut-zappos --model PLO-LLM --use_adapter \
      --lr 5e-4 --epochs 10 --train_batch_size 32 --eval_batch_size 32 \
      --gradient_accumulation_steps 2 --level 4 --lamda 0.7 --llm_w 1.0 \
      --tau 1.0 --label_smooth --ls_e 0.5 --seed 2134 \
      --best_model_metric best_hm --save_path outputs/plo_llm_ut-zappos
    ;;
  cgqa)
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python train.py \
      --dataset cgqa --model PLO-LLM --use_adapter \
      --lr 5e-5 --epochs 20 --train_batch_size 20 --eval_batch_size 32 \
      --gradient_accumulation_steps 1 --level 4 --lamda 0.7 --llm_w 1.0 \
      --tau 1.0 --label_smooth --ls_e 0.2 --seed 0 \
      --best_model_metric best_hm --save_path outputs/plo_llm_cgqa
    ;;
  *)
    echo "Unknown dataset: ${DATASET} (expected: mit-states | ut-zappos | cgqa)"
    exit 1
    ;;
esac
