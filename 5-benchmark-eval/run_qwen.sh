#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════
# ArtcomBench Faithfulness Evaluation -- launcher script
# Edit the parameters below, then run: bash run.sh
# ══════════════════════════════════════════════════════════════════════════

# -- Candidate model config (Stage A: multimodal aesthetic commentary generation; must support vision) --
CANDIDATE_MODEL="qwen3.6-plus"
CANDIDATE_API_KEY=""
CANDIDATE_BASE_URL="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"

# -- Judge model config (Stage C: faithfulness scoring) --
JUDGE_MODEL="qwen3.6-plus"           # text-only judges can be swapped for deepseek-chat, etc.
JUDGE_API_KEY=""
JUDGE_BASE_URL="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
JUDGE_MAX_TOKENS=32768               # Stage C emits a lot of JSON; don't set this too low

# -- Data paths --
DATA_JSONL="data/eval_text/1.jsonl"                 # gold data file
IMAGE_DIR="data/eval_text/package_1_images"         # image directory
OUTPUT_DIR="outputs/test_qwen_8"                 # output directory

# -- Run control --
CONCURRENCY=50                        # max concurrent API requests
LIMIT="50"                            # run only the first N items (empty = all)
ENABLE_THINKING=true                 # judge model deep thinking (supported by qwen3.6-plus etc.; set false for DeepSeek)
CANDIDATE_THINKING=true             # candidate model (Stage A) deep-thinking toggle
MAX_JSON_RETRIES=2                   # max retries on JSON parse failure
JUDGE_WITH_IMAGE=false               # whether to send the image to the judge (set false for text-only models)

# ══════════════════════════════════════════════════════════════════════════
# No need to edit below
# ══════════════════════════════════════════════════════════════════════════

set -euo pipefail

CMD=(
    python eval_pipeline.py
    --data                "$DATA_JSONL"
    --image-dir           "$IMAGE_DIR"
    --output              "$OUTPUT_DIR"
    --candidate-model     "$CANDIDATE_MODEL"
    --candidate-api-key   "$CANDIDATE_API_KEY"
    --judge-model         "$JUDGE_MODEL"
    --judge-api-key       "$JUDGE_API_KEY"
    --judge-max-tokens    "$JUDGE_MAX_TOKENS"
    --concurrency         "$CONCURRENCY"
)

[[ -n "$CANDIDATE_BASE_URL" ]]           && CMD+=(--candidate-base-url "$CANDIDATE_BASE_URL")
[[ -n "$JUDGE_BASE_URL"     ]]           && CMD+=(--judge-base-url     "$JUDGE_BASE_URL")
[[ -n "$LIMIT"              ]]           && CMD+=(--limit "$LIMIT")
[[ "$ENABLE_THINKING"       == "true" ]] && CMD+=(--enable-thinking)
[[ "$CANDIDATE_THINKING"    == "true" ]] && CMD+=(--candidate-enable-thinking)
[[ -n "$MAX_JSON_RETRIES"   ]]           && CMD+=(--max-json-retries "$MAX_JSON_RETRIES")
[[ "$JUDGE_WITH_IMAGE"      != "true" ]] && CMD+=(--no-judge-image)

echo "════════════════════════════════════════════════════════"
echo "  ArtcomBench Faithfulness Eval"
echo "  candidate_model    : $CANDIDATE_MODEL"
echo "  candidate_url      : ${CANDIDATE_BASE_URL:-openai-official}"
echo "  candidate_thinking : $CANDIDATE_THINKING"
echo "  judge_model        : $JUDGE_MODEL"
echo "  judge_url          : ${JUDGE_BASE_URL:-openai-official}"
echo "  concurrency        : $CONCURRENCY"
echo "  limit              : ${LIMIT:-all}"
echo "  enable_thinking    : $ENABLE_THINKING"
echo "  max_json_retries   : $MAX_JSON_RETRIES"
echo "  judge_with_image   : $JUDGE_WITH_IMAGE"
echo "  output             : $OUTPUT_DIR"
echo "════════════════════════════════════════════════════════"

"${CMD[@]}"
