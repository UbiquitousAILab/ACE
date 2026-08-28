#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODEL_KEY="${1:-${MODEL_KEY:-olmoe}}"
TASK_KEY="${2:-${TASK_KEY:-commonsense}}"
SHARED_ARGS=""

case "$MODEL_KEY" in
  olmoe)
    MODEL_NAME="allenai/OLMoE-1B-7B-0125"
    COMMON_CONFIG="configs/olmoe.yaml"
    LONG_CONFIG="configs/olmoe_math.yaml"
    ;;
  qwen)
    MODEL_NAME="Qwen/Qwen1.5-MoE-A2.7B"
    COMMON_CONFIG="configs/qwen.yaml"
    LONG_CONFIG="configs/qwen_math.yaml"
    SHARED_ARGS="--include_shared_expert_lora"
    ;;
  moonlight)
    MODEL_NAME="moonshotai/Moonlight-16B-A3B"
    COMMON_CONFIG="configs/moonlight.yaml"
    LONG_CONFIG="configs/moonlight_math_code.yaml"
    SHARED_ARGS="--include_shared_expert_lora"
    ;;
  kimi)
    MODEL_NAME="moonshotai/Kimi-Linear-48B-A3B-Base"
    COMMON_CONFIG="configs/kimi.yaml"
    LONG_CONFIG="configs/kimi.yaml"
    SHARED_ARGS="--include_shared_expert_lora"
    ;;
  *)
    echo "Unknown model '$MODEL_KEY'. Choose: olmoe, qwen, moonlight, kimi" >&2
    exit 2
    ;;
esac

case "$TASK_KEY" in
  commonsense)
    DATASET="commonsense_170k"
    CONFIG="$COMMON_CONFIG"
    ;;
  math)
    DATASET="metamathqa"
    CONFIG="$LONG_CONFIG"
    ;;
  code)
    DATASET="codefeedback"
    CONFIG="$LONG_CONFIG"
    ;;
  legal)
    DATASET="legal"
    CONFIG="$COMMON_CONFIG"
    ;;
  *)
    echo "Unknown task '$TASK_KEY'. Choose: commonsense, math, code, legal" >&2
    exit 2
    ;;
esac

export MODEL_NAME DATASET CONFIG
export OUTPUT_DIR="${OUTPUT_DIR:-results/${MODEL_KEY}/${TASK_KEY}/ace}"
export OUTPUT_NAME="${OUTPUT_NAME:-ace_r${LORA_R:-2}}"

if [[ -n "$SHARED_ARGS" ]]; then
  export EXTRA_ARGS="$SHARED_ARGS ${EXTRA_ARGS:-}"
fi

exec bash scripts/train_ace.sh
