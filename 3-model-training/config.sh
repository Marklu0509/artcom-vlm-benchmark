#!/bin/bash
# ============================================================
# Path configuration -- edit this for your actual environment
# All other scripts source this file
# ============================================================

# Model weights directory (HuggingFace format: config.json / model.safetensors, etc.)
export MODEL_PATH="${MODEL_PATH:-/root/autodl-fs/models/Qwen3-VL-8B-Thinking}"

# LLaMA-Factory source directory
export LLAMA_FACTORY_DIR="${LLAMA_FACTORY_DIR:-/root/autodl-fs/code/LLaMA-Factory}"

# Checkpoint output root (a fast SSD is recommended)
export OUTPUT_ROOT="${OUTPUT_ROOT:-/root/autodl-tmp/checkpoints}"

# Conda environment path (or just the conda environment name)
export CONDA_ENV_PATH="${CONDA_ENV_PATH:-/root/autodl-fs/conda_envs/llama_factory}"

# ============================================================
# The settings below usually do not need changing
# ============================================================
export SMOKETEST_OUTPUT="${OUTPUT_ROOT}/qwen3vl_8b_lora_smoketest"
export TRAIN_OUTPUT="${OUTPUT_ROOT}/qwen3vl_8b_lora"

# Activate the conda environment
_activate_env() {
    source /root/miniconda3/etc/profile.d/conda.sh 2>/dev/null || \
    source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || \
    source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null
    conda activate "${CONDA_ENV_PATH}"
}
