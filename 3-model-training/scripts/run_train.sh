#!/bin/bash
# ============================================================
# Full LoRA training script
# Edit the paths in config.sh, and configs/qwen3vl_8b_lora_train.yaml
# (dataset / num_train_epochs), then run
# ============================================================
set -e
source "$(dirname "$0")/../config.sh"
_activate_env

echo "===== LoRA Training: Qwen3-VL-8B ====="
echo "LLaMA-Factory: ${LLAMA_FACTORY_DIR}"
echo "Model path:     ${MODEL_PATH}"
echo "Output path:    ${TRAIN_OUTPUT}"
echo ""

TMPCONF=$(mktemp /tmp/train_XXXX.yaml)
sed \
    -e "s|__MODEL_PATH__|${MODEL_PATH}|g" \
    -e "s|__OUTPUT_DIR__|${TRAIN_OUTPUT}|g" \
    -e "s|__LLAMA_FACTORY_DIR__|${LLAMA_FACTORY_DIR}|g" \
    "$(dirname "$0")/../configs/qwen3vl_8b_lora_train.yaml" > "${TMPCONF}"

cd "${LLAMA_FACTORY_DIR}"

# Run in the background (survives SSH disconnects); logs go to OUTPUT_ROOT
LOG_FILE="${TRAIN_OUTPUT}/train.log"
PID_FILE="${TRAIN_OUTPUT}/train.pid"
mkdir -p "${TRAIN_OUTPUT}"

nohup llamafactory-cli train "${TMPCONF}" \
    > "${LOG_FILE}" 2>&1 &
echo $! > "${PID_FILE}"

echo "Training started in the background (PID: $(cat "${PID_FILE}"))"
echo "Tail the logs live:"
echo "  tail -f ${LOG_FILE}"
echo ""
echo "Stop training:"
echo "  kill \$(cat ${PID_FILE})"
