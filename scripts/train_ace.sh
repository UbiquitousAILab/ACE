#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_NAME="${MODEL_NAME:-allenai/OLMoE-1B-7B-0125}"
DATASET="${DATASET:-commonsense_170k}"
CONFIG="${CONFIG:-configs/olmoe.yaml}"

# EXTRA_ARGS is intentionally word-split for additional documented CLI flags.
# shellcheck disable=SC2086
"$PYTHON_BIN" train_ace.py \
  --base_model_path "$MODEL_NAME" \
  --train_dataset "$DATASET" --dataset_split train --train_config "$CONFIG" \
  --lora_r "${LORA_R:-2}" --lora_alpha "${LORA_ALPHA:-16}" \
  --lora_dropout "${LORA_DROPOUT:-0.05}" \
  --output_dir "${OUTPUT_DIR:-results/ace}" --output_name "${OUTPUT_NAME:-ace}" \
  --gpu_id "${GPU_ID:-0}" --seed "${SEED:-0}" \
  --cluster_reset_mode rand_non_anchor --merge_step "${MERGE_STEP:-150}" \
  --merge_gamma "${MERGE_GAMMA:-0.8}" --louvain_mode option_a \
  --merge_kinds gate_proj,up_proj --cka_token_budget "${CKA_TOKEN_BUDGET:-10000}" \
  --init_same ${EXTRA_ARGS:-}
