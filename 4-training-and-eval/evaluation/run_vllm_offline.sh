#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════
# vLLM offline batch inference evaluation (no server; one process runs Stages A/B/C/D)
#
#   Stage A: vllm.LLM.chat() offline batch inference (GPU)
#   Stage B: split candidate into claims along 10 dimension headings
#   Stage C: judge API bidirectional scoring (precision + recall)
#   Stage D: aggregate sample / corpus metrics
#
# This single script produces all artifacts in one go; no other scripts needed.
#
# Usage: launch with bash directly; to change params, edit the assignments below
#   bash run_vllm_offline.sh
# ══════════════════════════════════════════════════════════════════════════

set -euo pipefail

# -- Python / model --
PYTHON_BIN="/root/autodl-fs/conda_envs/vllm/bin/python"
MODEL_PATH="/root/autodl-tmp/models/Qwen3-VL-8B-Thinking"

# -- Data / output --
DATA_JSONL="data/eval_text/1.jsonl"
IMAGE_DIR="data/eval_images/package_1_images"
OUTPUT_DIR="outputs/base-all1"
LIMIT=""           # empty string ("") = full run

# ── vLLM engine ───────────────────────────────────────────────────────────
DTYPE="bfloat16"
MAX_MODEL_LEN="16384"
GPU_MEM_UTIL="0.85"
TENSOR_PARALLEL="1"

# -- Sampling (Qwen3 thinking official recommendation) --
TEMPERATURE="0.6"
TOP_P="0.95"
TOP_K="20"
REP_PENALTY="1.05"
PRESENCE_PENALTY="0.0"
MAX_NEW_TOKENS="4096"
SEED="42"

# -- Judge (Stage C) -- supports both qwen / deepseek backends --
JUDGE_BACKEND="deepseek"   # qwen | deepseek
JUDGE_CONCURRENCY="30"
JUDGE_MAX_TOKENS="16384"
MAX_JSON_RETRIES="3"

# Qwen preset (DashScope international)
QWEN_JUDGE_MODEL="qwen3.6-plus"
QWEN_JUDGE_BASE_URL="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
QWEN_JUDGE_API_KEY=""
QWEN_JUDGE_WITH_IMAGE="false"

# DeepSeek preset (OpenAI-compatible API; model name passed through, "deepseek-v4" works too)
DEEPSEEK_JUDGE_MODEL="deepseek-reasoner"
DEEPSEEK_JUDGE_BASE_URL="https://api.deepseek.com/v1"
DEEPSEEK_JUDGE_API_KEY=""
DEEPSEEK_JUDGE_WITH_IMAGE="false"   # deepseek-chat / -reasoner are text-only; must be false

case "$JUDGE_BACKEND" in
    qwen)
        JUDGE_MODEL="$QWEN_JUDGE_MODEL"
        JUDGE_BASE_URL="$QWEN_JUDGE_BASE_URL"
        JUDGE_API_KEY="$QWEN_JUDGE_API_KEY"
        JUDGE_WITH_IMAGE="$QWEN_JUDGE_WITH_IMAGE"
        ;;
    deepseek)
        JUDGE_MODEL="$DEEPSEEK_JUDGE_MODEL"
        JUDGE_BASE_URL="$DEEPSEEK_JUDGE_BASE_URL"
        JUDGE_API_KEY="$DEEPSEEK_JUDGE_API_KEY"
        JUDGE_WITH_IMAGE="$DEEPSEEK_JUDGE_WITH_IMAGE"
        ;;
    *)
        echo "[ERROR] Unknown JUDGE_BACKEND='$JUDGE_BACKEND' (qwen | deepseek)" >&2
        exit 1
        ;;
esac

# -- Flow control --
STAGE_A_ONLY="false"   # true -> run only local inference (Stage A), skip the judge API
RESUME="true"         # true -> skip samples already done in OUTPUT_DIR (applies to A and B/C/D)

# ══════════════════════════════════════════════════════════════════════════
# Preflight checks
# ══════════════════════════════════════════════════════════════════════════
[[ -x "$PYTHON_BIN" ]] || { echo "[ERROR] python not found: $PYTHON_BIN" >&2; exit 1; }
[[ -d "$MODEL_PATH" ]] || { echo "[ERROR] model directory not found: $MODEL_PATH" >&2; exit 1; }
if [[ "$STAGE_A_ONLY" != "true" && -z "$JUDGE_API_KEY" ]]; then
    echo "[ERROR] JUDGE_API_KEY is empty (backend=$JUDGE_BACKEND, and STAGE_A_ONLY=true is not set)" >&2
    echo "  Please export DASHSCOPE_API_KEY=... or DEEPSEEK_API_KEY=..., or edit the preset in this script" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
cd "$(dirname "$0")"

CMD=(
    "$PYTHON_BIN" run_vllm_offline.py
    --model-path             "$MODEL_PATH"
    --data                   "$DATA_JSONL"
    --image-dir              "$IMAGE_DIR"
    --output                 "$OUTPUT_DIR"
    --dtype                  "$DTYPE"
    --max-model-len          "$MAX_MODEL_LEN"
    --gpu-memory-utilization "$GPU_MEM_UTIL"
    --tensor-parallel-size   "$TENSOR_PARALLEL"
    --temperature            "$TEMPERATURE"
    --top-p                  "$TOP_P"
    --top-k                  "$TOP_K"
    --repetition-penalty     "$REP_PENALTY"
    --presence-penalty       "$PRESENCE_PENALTY"
    --max-new-tokens         "$MAX_NEW_TOKENS"
    --seed                   "$SEED"
    --judge-model            "$JUDGE_MODEL"
    --judge-api-key          "$JUDGE_API_KEY"
    --judge-base-url         "$JUDGE_BASE_URL"
    --judge-max-tokens       "$JUDGE_MAX_TOKENS"
    --judge-concurrency      "$JUDGE_CONCURRENCY"
    --max-json-retries       "$MAX_JSON_RETRIES"
)
[[ -n "$LIMIT" ]]                    && CMD+=(--limit "$LIMIT")
[[ "$JUDGE_WITH_IMAGE" != "true" ]]  && CMD+=(--no-judge-image)
[[ "$STAGE_A_ONLY"     == "true" ]]  && CMD+=(--stage-a-only)
[[ "$RESUME"           == "true" ]]  && CMD+=(--resume)

echo "════════════════════════════════════════════════════════"
echo " ArtcomBench eval — vLLM OFFLINE batch (Stage A/B/C/D)"
echo "  model        : $MODEL_PATH"
echo "  data         : $DATA_JSONL    limit: ${LIMIT:-all}"
echo "  output       : $OUTPUT_DIR"
echo "  sampling     : T=$TEMPERATURE top_p=$TOP_P top_k=$TOP_K rep=$REP_PENALTY"
echo "  judge        : [$JUDGE_BACKEND] $JUDGE_MODEL @ $JUDGE_BASE_URL  (conc=$JUDGE_CONCURRENCY, with_image=$JUDGE_WITH_IMAGE)"
echo "  flow         : stage_a_only=$STAGE_A_ONLY   resume=$RESUME"
echo "════════════════════════════════════════════════════════"

exec "${CMD[@]}"
