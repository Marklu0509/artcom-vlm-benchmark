#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════
# ArtcomBench evaluation launcher -- for the Qwen3-VL-8B LoRA fine-tuned model
# Edit the parameters below, then run: bash run_mine.sh
# ══════════════════════════════════════════════════════════════════════════

# -- Candidate model config (Stage A: your fine-tuned model, must already be served via API) --
CANDIDATE_MODEL="default"                        # LLaMA-Factory API default model name
CANDIDATE_API_KEY="EMPTY"
CANDIDATE_BASE_URL="http://localhost:8000/v1"    # points to the local LLaMA-Factory / vLLM service

# -- Judge model config (Stage C: score with a strong model; needs a real API key) --
JUDGE_MODEL="qwen3.6-plus"
JUDGE_API_KEY=""                                 # <- fill in your DashScope API key
JUDGE_BASE_URL="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
JUDGE_MAX_TOKENS=32768

# -- Data paths --
DATA_JSONL="data/eval_text/1.jsonl"
IMAGE_DIR="data/eval_text/package_1_images"
OUTPUT_DIR="outputs/qwen3vl-8b-lora-eval"

# -- Run control --
CONCURRENCY=4          # keep concurrency low for the local model service
LIMIT="10"             # run 10 first to validate; then set 50 or leave empty for the full set
ENABLE_THINKING=false  # judge model deep thinking (supported by qwen3.6-plus, but token-heavy)
CANDIDATE_THINKING=true  # your model is the Thinking variant; recommended on
MAX_JSON_RETRIES=2
JUDGE_WITH_IMAGE=false   # the judge doesn't need the image (saves cost)

# ══════════════════════════════════════════════════════════════════════════
# No need to edit below
# ══════════════════════════════════════════════════════════════════════════

set -euo pipefail

CMD=(
    python eval_pipeline.py
    --data          "$DATA_JSONL"
    --image-dir     "$IMAGE_DIR"
    --output        "$OUTPUT_DIR"
    --candidate-model    "$CANDIDATE_MODEL"
    --candidate-api-key  "$CANDIDATE_API_KEY"
    --candidate-base-url "$CANDIDATE_BASE_URL"
    --judge-model        "$JUDGE_MODEL"
    --judge-api-key      "$JUDGE_API_KEY"
    --judge-base-url     "$JUDGE_BASE_URL"
    --judge-max-tokens   "$JUDGE_MAX_TOKENS"
    --concurrency        "$CONCURRENCY"
    --max-json-retries   "$MAX_JSON_RETRIES"
)

[[ -n "$LIMIT" ]]               && CMD+=(--limit "$LIMIT")
[[ "$ENABLE_THINKING"    == "true" ]] && CMD+=(--enable-thinking)
[[ "$CANDIDATE_THINKING" == "true" ]] && CMD+=(--candidate-enable-thinking)
[[ "$JUDGE_WITH_IMAGE"   != "true" ]] && CMD+=(--no-judge-image)

echo "════════════════════════════════════════════════════════"
echo " ArtcomBench Faithfulness Eval — Qwen3-VL-8B LoRA"
echo " candidate_model : $CANDIDATE_MODEL"
echo " candidate_url   : $CANDIDATE_BASE_URL"
echo " judge_model     : $JUDGE_MODEL"
echo " concurrency     : $CONCURRENCY"
echo " limit           : ${LIMIT:-all}"
echo " candidate_think : $CANDIDATE_THINKING"
echo " judge_with_img  : $JUDGE_WITH_IMAGE"
echo " output          : $OUTPUT_DIR"
echo "════════════════════════════════════════════════════════"

"${CMD[@]}"
