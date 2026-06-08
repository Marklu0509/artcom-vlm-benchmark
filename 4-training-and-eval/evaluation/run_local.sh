#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════
# ArtcomBench evaluation launcher -- local HF inference path
# Loads base + LoRA directly; no need to start vLLM / LLaMA-Factory API first.
# Edit the parameters below, then run: bash run_local.sh
# ══════════════════════════════════════════════════════════════════════════

set -euo pipefail

# -- Python environment (with transformers >= 5.x, peft, qwen-vl-utils) --
PYTHON_BIN="${PYTHON_BIN:-/root/autodl-fs/conda_envs/llama_factory/bin/python}"

# -- Candidate model (Stage A: local base + optional LoRA) --
LOCAL_MODEL_PATH="/root/autodl-fs/models/Qwen3-VL-8B-Thinking"
LOCAL_LORA_PATH="/root/autodl-fs/output/qwen3vl-8b-aesthetic-lora"  # empty string "" = do not load LoRA
LOCAL_DEVICE="auto"
LOCAL_DTYPE="bfloat16"
LOCAL_MAX_NEW_TOKENS=4096
LOCAL_NO_MERGE_LORA=false   # true keeps the PEFT modules (no merge), for debugging

# -- Judge model (Stage C: API, KEY required) --
JUDGE_MODEL="qwen3.6-plus"
JUDGE_API_KEY="${DASHSCOPE_API_KEY:-}"
JUDGE_BASE_URL="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
JUDGE_MAX_TOKENS=32768

# -- Data paths --
DATA_JSONL="data/eval_text/1.jsonl"
IMAGE_DIR="data/eval_text/package_1_images"
OUTPUT_DIR="outputs/qwen3vl-8b-lora-local-eval"

# -- Run control --
JUDGE_CONCURRENCY=4         # judge uses the API, can run concurrently
LIMIT="3"                   # validate the flow on a few first; raise it or leave empty for full run
ENABLE_THINKING=false       # judge model deep-thinking toggle
MAX_JSON_RETRIES=2
JUDGE_WITH_IMAGE=false      # whether the judge sees the image (true is more accurate but pricier)

# ══════════════════════════════════════════════════════════════════════════
# No need to edit below
# ══════════════════════════════════════════════════════════════════════════

if [[ -z "${JUDGE_API_KEY}" ]]; then
    echo "[ERROR] JUDGE_API_KEY is empty. Set it via DASHSCOPE_API_KEY or fill it in the script." >&2
    exit 1
fi

CMD=(
    "$PYTHON_BIN" eval_pipeline.py
    --backend             "local"
    --local-model-path    "$LOCAL_MODEL_PATH"
    --local-device        "$LOCAL_DEVICE"
    --local-dtype         "$LOCAL_DTYPE"
    --local-max-new-tokens "$LOCAL_MAX_NEW_TOKENS"
    --data                "$DATA_JSONL"
    --image-dir           "$IMAGE_DIR"
    --output              "$OUTPUT_DIR"
    --judge-model         "$JUDGE_MODEL"
    --judge-api-key       "$JUDGE_API_KEY"
    --judge-base-url      "$JUDGE_BASE_URL"
    --judge-max-tokens    "$JUDGE_MAX_TOKENS"
    --judge-concurrency   "$JUDGE_CONCURRENCY"
    --max-json-retries    "$MAX_JSON_RETRIES"
)

[[ -n "$LOCAL_LORA_PATH" ]]    && CMD+=(--local-lora-path "$LOCAL_LORA_PATH")
[[ "$LOCAL_NO_MERGE_LORA" == "true" ]] && CMD+=(--local-no-merge-lora)
[[ -n "$LIMIT" ]]              && CMD+=(--limit "$LIMIT")
[[ "$ENABLE_THINKING" == "true" ]] && CMD+=(--enable-thinking)
[[ "$JUDGE_WITH_IMAGE" != "true" ]] && CMD+=(--no-judge-image)

echo "════════════════════════════════════════════════════════"
echo " ArtcomBench Local-HF Eval — Qwen3-VL-8B (+LoRA)"
echo " local_model    : $LOCAL_MODEL_PATH"
echo " local_lora     : ${LOCAL_LORA_PATH:-<none>}"
echo " judge_model    : $JUDGE_MODEL"
echo " data           : $DATA_JSONL"
echo " output         : $OUTPUT_DIR"
echo " limit          : ${LIMIT:-all}"
echo " judge_concurrency : $JUDGE_CONCURRENCY"
echo "════════════════════════════════════════════════════════"

"${CMD[@]}"
