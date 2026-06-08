#!/bin/bash
# ============================================================
# Download Qwen3-VL-8B-Thinking model weights
# Supports both ModelScope (recommended in China) and HuggingFace
# ============================================================
set -e
source "$(dirname "$0")/../config.sh"

mkdir -p "${MODEL_PATH}"

echo "Target path: ${MODEL_PATH}"
echo ""

# Prefer ModelScope (faster in China)
if python3 -c "import modelscope" 2>/dev/null; then
    echo "Downloading with ModelScope..."
    pip install modelscope -q
    python3 - <<EOF
from modelscope import snapshot_download
snapshot_download(
    model_id="Qwen/Qwen3-VL-8B-Thinking",
    local_dir="${MODEL_PATH}",
)
EOF
else
    echo "Downloading with HuggingFace (slower in China; you can set an HF_ENDPOINT mirror)..."
    pip install huggingface_hub -q
    python3 - <<EOF
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Qwen/Qwen3-VL-8B-Thinking",
    local_dir="${MODEL_PATH}",
    ignore_patterns=["*.msgpack", "*.h5", "flax_*"],
)
EOF
fi

echo ""
echo "Model download complete: ${MODEL_PATH}"
echo "Next step: verify inference"
echo "  python inference_test.py"
