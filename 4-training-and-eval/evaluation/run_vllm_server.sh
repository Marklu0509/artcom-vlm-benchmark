#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════
# Start the vLLM OpenAI-compatible server (a local long-running process)
# Once up, the service listens on http://localhost:$PORT/v1 and can be called by eval scripts / the OpenAI SDK.
# ══════════════════════════════════════════════════════════════════════════
#
# Prerequisites:
#   1) vLLM already installed via bash install_vllm.sh
#   2) LoRA already merged: python merge_lora.py --base ... --lora ... --out $MODEL_PATH
#
# After starting:
#   - Health check:  curl http://localhost:8000/v1/models
#   - Background log: tail -f $LOG_FILE
#   - Stop service:  kill $(cat $PID_FILE)   or   pkill -f vllm.entrypoints.openai.api_server
# ══════════════════════════════════════════════════════════════════════════

set -euo pipefail

# -- env / paths --
VLLM_ENV="${VLLM_ENV:-/root/autodl-fs/conda_envs/vllm}"
PYTHON_BIN="$VLLM_ENV/bin/python"

MODEL_PATH="${MODEL_PATH:-/root/autodl-fs/models/qwen3vl-8b-aesthetic-merged}"
SERVED_NAME="${SERVED_NAME:-qwen3vl-aesthetic}"

# -- server config --
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

# Inference params
DTYPE="${DTYPE:-bfloat16}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"   # A800-80G single card: 0.85 ≈ 68GB
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"  # Qwen3-VL defaults to 128k; cap at 16k to save VRAM
TENSOR_PARALLEL="${TENSOR_PARALLEL:-1}"  # single card=1; set to the GPU count for multi-card
LIMIT_MM_PER_PROMPT="${LIMIT_MM_PER_PROMPT:-{\"image\":1}}"  # one image per item (eval setting; vLLM >=0.11 needs JSON)

# trust_remote_code is only needed when the base model has custom code; Qwen3-VL is in mainline transformers
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-true}"

# -- Background run control --
LOG_DIR="${LOG_DIR:-/root/autodl-tmp/logs/vllm}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/vllm_server.log}"
PID_FILE="${PID_FILE:-$LOG_DIR/vllm_server.pid}"
RUN_FOREGROUND="${RUN_FOREGROUND:-false}"   # true=foreground debug; false=background nohup

mkdir -p "$LOG_DIR"

# ══════════════════════════════════════════════════════════════════════════
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "[ERROR] $PYTHON_BIN not found; run bash install_vllm.sh first" >&2
    exit 1
fi
if [[ ! -d "$MODEL_PATH" ]]; then
    echo "[ERROR] Merged model not found: $MODEL_PATH" >&2
    echo "        Run merge_lora.py to create it, or change the MODEL_PATH env var" >&2
    exit 1
fi

# Don't start again if an instance is already on this port
if curl -fsS "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then
    echo "[INFO] vLLM server already running on :$PORT; skipping start."
    curl -s "http://localhost:$PORT/v1/models" | head -c 400; echo
    exit 0
fi

# Clean up EngineCore child processes left by a previous crash (they hold GPU VRAM)
GPU_PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -v "^$" || true)
if [[ -n "$GPU_PIDS" ]]; then
    echo "[WARN] Found stale GPU processes, killing: $GPU_PIDS"
    for p in $GPU_PIDS; do
        cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
        if [[ "$cmd" == *vllm* || "$cmd" == *EngineCore* || "$cmd" == *python* ]]; then
            echo "  kill -9 $p   ($cmd)"
            kill -9 "$p" 2>/dev/null || true
        fi
    done
    sleep 2
fi

CMD=(
    "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server
    --model                "$MODEL_PATH"
    --served-model-name    "$SERVED_NAME"
    --host                 "$HOST"
    --port                 "$PORT"
    --dtype                "$DTYPE"
    --max-model-len        "$MAX_MODEL_LEN"
    --gpu-memory-utilization "$GPU_MEM_UTIL"
    --tensor-parallel-size "$TENSOR_PARALLEL"
    --limit-mm-per-prompt  "$LIMIT_MM_PER_PROMPT"
)
[[ "$TRUST_REMOTE_CODE" == "true" ]] && CMD+=(--trust-remote-code)

echo "════════════════════════════════════════════════════════"
echo " Starting vLLM OpenAI server"
echo "   model        : $MODEL_PATH"
echo "   served name  : $SERVED_NAME"
echo "   listen       : http://$HOST:$PORT/v1"
echo "   max_model_len: $MAX_MODEL_LEN   gpu_util: $GPU_MEM_UTIL   dtype: $DTYPE"
echo "   log file     : $LOG_FILE"
echo "════════════════════════════════════════════════════════"

if [[ "$RUN_FOREGROUND" == "true" ]]; then
    exec "${CMD[@]}"
else
    nohup "${CMD[@]}" >"$LOG_FILE" 2>&1 &
    pid=$!
    echo "$pid" >"$PID_FILE"
    echo "[OK] vLLM server pid=$pid log=$LOG_FILE"
    echo "Waiting for load (first time ~60-180s; watch /v1/models until served-model-name appears):"
    echo "  curl -s http://localhost:$PORT/v1/models"
fi
