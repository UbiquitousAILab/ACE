#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
: "${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to a final_checkpoint directory}"

DATASET="${DATASET:-commonsense}"

# shellcheck disable=SC2086
"${PYTHON_BIN:-python}" eval_ace.py \
  --model_name "${MODEL_NAME:-allenai/OLMoE-1B-7B-0125}" \
  --dataset "$DATASET" --checkpoint_path "$CHECKPOINT_PATH" \
  --batch_size "${BATCH_SIZE:-64}" --max_new_tokens "${MAX_NEW_TOKENS:-32}" \
  --seed "${SEED:-0}" --gpu_id "${GPU_ID:-0}" ${EXTRA_ARGS:-}
