#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# EXTRA_ARGS may select another baseline, e.g. --use_dora or --use_adalora.
# shellcheck disable=SC2086
"${PYTHON_BIN:-python}" train_baseline.py \
  --base_model_path "${MODEL_NAME:-allenai/OLMoE-1B-7B-0125}" \
  --train_dataset "${DATASET:-commonsense_170k}" --dataset_split train \
  --train_config "${CONFIG:-configs/olmoe.yaml}" \
  --lora_r "${LORA_R:-2}" --lora_alpha "${LORA_ALPHA:-16}" \
  --lora_dropout "${LORA_DROPOUT:-0.05}" \
  --output_dir "${OUTPUT_DIR:-results/baseline}" --output_name "${OUTPUT_NAME:-lora}" \
  --gpu_id "${GPU_ID:-0}" --seed "${SEED:-0}" ${EXTRA_ARGS:-}
