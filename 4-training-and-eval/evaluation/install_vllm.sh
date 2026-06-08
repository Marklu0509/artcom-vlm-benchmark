#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════
# One-time install: create a separate env under /root/autodl-fs/conda_envs/vllm with the latest vLLM
# ══════════════════════════════════════════════════════════════════════════
# Why a separate env:
#   - vLLM pins transformers tightly (usually 4.55+ but below the latest 5.x)
#   - Sharing the existing llama_factory env (transformers 5.2.0) would very likely conflict
#   - vLLM CUDA wheels align with the project's torch 2.8 + cu128, so pip install works directly
#
# Usage:
#   bash install_vllm.sh
# ══════════════════════════════════════════════════════════════════════════

set -euo pipefail

ENV_PREFIX="${ENV_PREFIX:-/root/autodl-fs/conda_envs/vllm}"
PY_VER="${PY_VER:-3.11}"
VLLM_VERSION="${VLLM_VERSION:-}"   # empty -> pip installs latest; set e.g. 0.10.1 to pin

CONDA_BIN="${CONDA_BIN:-/root/miniconda3/bin/conda}"

# AutoDL system disk is usually only 30GB, and pip cache defaults to ~/.cache/pip,
# installing vLLM + torch + cuda wheels easily fills it. Redirect the cache to NFS.
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/root/autodl-fs/cache/pip}"
export TMPDIR="${TMPDIR:-/root/autodl-fs/cache/tmp}"
export HF_HOME="${HF_HOME:-/root/autodl-fs/cache/huggingface}"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" "$HF_HOME"
echo "[INFO] PIP_CACHE_DIR = $PIP_CACHE_DIR"
echo "[INFO] TMPDIR        = $TMPDIR"
echo "[INFO] HF_HOME       = $HF_HOME"

echo "════════════════════════════════════════════════════════"
echo " vLLM env install"
echo "   prefix : $ENV_PREFIX"
echo "   python : $PY_VER"
echo "   vllm   : ${VLLM_VERSION:-<latest>}"
echo "════════════════════════════════════════════════════════"

if [[ -d "$ENV_PREFIX" ]]; then
    echo "[INFO] env $ENV_PREFIX already exists; skipping conda create."
else
    "$CONDA_BIN" create -y --prefix "$ENV_PREFIX" "python=$PY_VER" pip
fi

PIP="$ENV_PREFIX/bin/pip"   # PIP_CACHE_DIR is injected via env var; pip uses it automatically

# Upgrade the pip toolchain
"$PIP" install -U pip setuptools wheel

# vLLM main package (pulls matching torch + transformers automatically)
if [[ -n "$VLLM_VERSION" ]]; then
    "$PIP" install "vllm==$VLLM_VERSION"
else
    "$PIP" install vllm
fi

# To reuse this env for eval_pipeline.py on the evaluation side, just add these two
"$PIP" install openai pydantic pillow

# qwen-vl-utils provides process_vision_info; vLLM depends on it for the Qwen3-VL path
"$PIP" install "qwen-vl-utils[decord]>=0.0.14" || true

echo "════════════════════════════════════════════════════════"
echo "[OK] vLLM env ready: $ENV_PREFIX"
"$PIP" show vllm | grep -E "^(Name|Version|Location):"
"$PIP" show transformers | grep -E "^(Name|Version):"
echo "════════════════════════════════════════════════════════"
echo
echo "Next steps:"
echo "  1) Merge LoRA: /root/autodl-fs/conda_envs/llama_factory/bin/python merge_lora.py \\"
echo "                    --base /root/autodl-fs/models/Qwen3-VL-8B-Thinking \\"
echo "                    --lora /root/autodl-fs/output/qwen3vl-8b-aesthetic-lora \\"
echo "                    --out  /root/autodl-fs/models/qwen3vl-8b-aesthetic-merged"
echo "  2) Start server: bash run_vllm_server.sh"
echo "  3) Run eval:     bash run_vllm_eval.sh"
