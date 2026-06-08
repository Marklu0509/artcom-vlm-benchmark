#!/bin/bash
# ============================================================
# One-click environment install script
# Edit the paths in config.sh before running
# ============================================================
set -e
source "$(dirname "$0")/config.sh"

echo "===== Step 1: Install Miniconda (skip if present)====="
if ! command -v conda &>/dev/null; then
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p ~/miniconda3
    source ~/miniconda3/etc/profile.d/conda.sh
    conda init bash
    echo "Miniconda installed. Reopen your terminal before continuing."
    exit 0
else
    echo "conda already exists, skipping."
fi

echo ""
echo "===== Step 2: Create conda environment ====="
if conda env list | grep -q "${CONDA_ENV_PATH}"; then
    echo "Environment already exists: ${CONDA_ENV_PATH}, skipping creation."
else
    conda create -p "${CONDA_ENV_PATH}" python=3.11 -y
    echo "Environment created: ${CONDA_ENV_PATH}"
fi
_activate_env

echo ""
echo "===== Step 3: Install PyTorch (CUDA 12.8) ====="
pip install torch==2.8.0 torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu128 -q

echo ""
echo "===== Step 4: Clone and install LLaMA-Factory ====="
mkdir -p "$(dirname "${LLAMA_FACTORY_DIR}")"
if [ -d "${LLAMA_FACTORY_DIR}" ]; then
    echo "LLaMA-Factory already exists, skipping clone."
else
    # In mainland China, replace with: https://gh-proxy.com/https://github.com/hiyouga/LLaMA-Factory.git
    git clone https://github.com/hiyouga/LLaMA-Factory.git "${LLAMA_FACTORY_DIR}"
fi
cd "${LLAMA_FACTORY_DIR}"
pip install -e ".[torch,metrics,deepspeed,bitsandbytes,vllm]" -q

echo ""
echo "===== Step 5: Install extra dependencies ====="
pip install transformers>=5.0.0 peft>=0.18.0 accelerate>=1.0.0 trl>=0.24.0 -q

echo ""
echo "===== Done! ====="
echo "Verify the install:"
echo "  source config.sh && llamafactory-cli version"
echo ""
echo "Next step: download the model"
echo "  bash scripts/download_model.sh"
