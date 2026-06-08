#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════
# Run evaluation through the local vLLM OpenAI server (candidate side)
# Reuses the existing --backend openai path; no pipeline code changes needed.
# ══════════════════════════════════════════════════════════════════════════
#
# Prerequisites:
#   1) bash install_vllm.sh
#   2) python merge_lora.py ...  -> produce the merged model
#   3) bash run_vllm_server.sh   -> start the server, wait until /v1/models returns 200
#
# Evaluation-side Python: the existing llama_factory env works (it has the openai package).
# ══════════════════════════════════════════════════════════════════════════

set -euo pipefail

# Evaluation-side python (not the vLLM env, to avoid transformers version drift; only needs the openai package)
PYTHON_BIN="${PYTHON_BIN:-/root/autodl-fs/conda_envs/llama_factory/bin/python}"

# -- Candidate: local vLLM server --
CANDIDATE_MODEL="${CANDIDATE_MODEL:-qwen3vl-aesthetic}"   # must match SERVED_NAME in run_vllm_server.sh
CANDIDATE_BASE_URL="${CANDIDATE_BASE_URL:-http://localhost:8000/v1}"
CANDIDATE_API_KEY="${CANDIDATE_API_KEY:-EMPTY}"

# ── Judge：DashScope / OpenAI ──────────────────────────────────────────────
JUDGE_MODEL="${JUDGE_MODEL:-qwen3.6-plus}"
JUDGE_API_KEY="${JUDGE_API_KEY:-${DASHSCOPE_API_KEY:-}}"
JUDGE_BASE_URL="${JUDGE_BASE_URL:-https://dashscope-intl.aliyuncs.com/compatible-mode/v1}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-32768}"

# -- Data paths --
DATA_JSONL="${DATA_JSONL:-data/eval_text/1.jsonl}"
IMAGE_DIR="${IMAGE_DIR:-data/eval_images/package_1_images}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/qwen3vl-8b-vllm-eval}"

# -- Run control --
# vLLM continuous-batches concurrent requests automatically; the candidate side can go to 8 or higher.
CANDIDATE_CONCURRENCY="${CANDIDATE_CONCURRENCY:-8}"
JUDGE_CONCURRENCY="${JUDGE_CONCURRENCY:-4}"
LIMIT="${LIMIT:-10}"                      # empty string = full run
ENABLE_THINKING="${ENABLE_THINKING:-false}"
JUDGE_WITH_IMAGE="${JUDGE_WITH_IMAGE:-false}"
MAX_JSON_RETRIES="${MAX_JSON_RETRIES:-2}"

# ══════════════════════════════════════════════════════════════════════════
if [[ -z "$JUDGE_API_KEY" ]]; then
    echo "[ERROR] JUDGE_API_KEY is empty. export DASHSCOPE_API_KEY=... or fill it in the script." >&2
    exit 1
fi

# Server health check
if ! curl -fsS "$CANDIDATE_BASE_URL/models" >/dev/null 2>&1; then
    echo "[ERROR] vLLM server not ready: cannot reach $CANDIDATE_BASE_URL/models" >&2
    echo "        Run bash run_vllm_server.sh first and wait for it to finish loading." >&2
    exit 1
fi
echo "[OK] vLLM server reachable. Available models:"
curl -s "$CANDIDATE_BASE_URL/models" | head -c 400; echo

CMD=(
    "$PYTHON_BIN" eval_pipeline.py
    --backend             openai
    --candidate-model     "$CANDIDATE_MODEL"
    --candidate-base-url  "$CANDIDATE_BASE_URL"
    --candidate-api-key   "$CANDIDATE_API_KEY"
    --judge-model         "$JUDGE_MODEL"
    --judge-api-key       "$JUDGE_API_KEY"
    --judge-base-url      "$JUDGE_BASE_URL"
    --judge-max-tokens    "$JUDGE_MAX_TOKENS"
    --candidate-concurrency "$CANDIDATE_CONCURRENCY"
    --judge-concurrency   "$JUDGE_CONCURRENCY"
    --max-json-retries    "$MAX_JSON_RETRIES"
    --data                "$DATA_JSONL"
    --image-dir           "$IMAGE_DIR"
    --output              "$OUTPUT_DIR"
)

[[ -n "$LIMIT" ]]                      && CMD+=(--limit "$LIMIT")
[[ "$ENABLE_THINKING"   == "true" ]]   && CMD+=(--enable-thinking)
[[ "$JUDGE_WITH_IMAGE"  != "true" ]]   && CMD+=(--no-judge-image)

echo "════════════════════════════════════════════════════════"
echo " ArtcomBench eval — vLLM (local OpenAI server)"
echo "  candidate  : $CANDIDATE_MODEL @ $CANDIDATE_BASE_URL"
echo "  judge      : $JUDGE_MODEL @ $JUDGE_BASE_URL"
echo "  data       : $DATA_JSONL"
echo "  output     : $OUTPUT_DIR"
echo "  limit      : ${LIMIT:-all}"
echo "  cand_conc  : $CANDIDATE_CONCURRENCY    judge_conc: $JUDGE_CONCURRENCY"
echo "════════════════════════════════════════════════════════"

"${CMD[@]}"
