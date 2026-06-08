#!/bin/bash
# ============================================================
# Smoke test: run 5 steps to verify the training pipeline works end to end
# Takes ~8 minutes (RTX 5090); needs ~18GB VRAM
# ============================================================
set -e
source "$(dirname "$0")/../config.sh"
_activate_env

echo "===== Smoke Test: Qwen3-VL-8B LoRA ====="
echo "LLaMA-Factory: ${LLAMA_FACTORY_DIR}"
echo "Model path:     ${MODEL_PATH}"
echo "Output path:    ${SMOKETEST_OUTPUT}"
echo ""

# Substitute the path placeholders in the config, then run
TMPCONF=$(mktemp /tmp/smoketest_XXXX.yaml)
sed \
    -e "s|__MODEL_PATH__|${MODEL_PATH}|g" \
    -e "s|__OUTPUT_DIR__|${SMOKETEST_OUTPUT}|g" \
    -e "s|__LLAMA_FACTORY_DIR__|${LLAMA_FACTORY_DIR}|g" \
    "$(dirname "$0")/../configs/qwen3vl_8b_lora_smoketest.yaml" > "${TMPCONF}"

cd "${LLAMA_FACTORY_DIR}"
llamafactory-cli train "${TMPCONF}"

echo ""
echo "Smoke test complete! Results in: ${SMOKETEST_OUTPUT}"
