#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
: "${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to an ACE final_checkpoint directory}"

MODEL_KEY="${1:-${MODEL_KEY:-olmoe}}"
TASK_KEY="${2:-${TASK_KEY:-commonsense}}"
case "$MODEL_KEY" in
  olmoe) MODEL_NAME="allenai/OLMoE-1B-7B-0125" ;;
  qwen) MODEL_NAME="Qwen/Qwen1.5-MoE-A2.7B" ;;
  moonlight) MODEL_NAME="moonshotai/Moonlight-16B-A3B" ;;
  kimi) MODEL_NAME="moonshotai/Kimi-Linear-48B-A3B-Base" ;;
  *)
    echo "Unknown model '$MODEL_KEY'. Choose: olmoe, qwen, moonlight, kimi" >&2
    exit 2
    ;;
esac

case "$TASK_KEY" in
  commonsense)
    DATASETS=(commonsense winogrande arc_c arc_e boolq obqa piqa siqa)
    DEFAULT_MAX_NEW_TOKENS=32
    ;;
  math)
    DATASETS=(gsm8k math)
    DEFAULT_MAX_NEW_TOKENS=1024
    ;;
  code)
    DATASETS=(humaneval)
    DEFAULT_MAX_NEW_TOKENS=1024
    ;;
  legal)
    DATASETS=(legal)
    DEFAULT_MAX_NEW_TOKENS=32
    ;;
  *)
    echo "Unknown task '$TASK_KEY'. Choose: commonsense, math, code, legal" >&2
    exit 2
    ;;
esac

export MODEL_NAME
for dataset in "${DATASETS[@]}"; do
  echo "[ACE] evaluating ${MODEL_KEY}/${dataset}"
  DATASET="$dataset" \
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-$DEFAULT_MAX_NEW_TOKENS}" \
  bash scripts/evaluate.sh
done
