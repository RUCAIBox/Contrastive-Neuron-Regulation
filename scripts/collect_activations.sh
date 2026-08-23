#!/usr/bin/env bash
set -euo pipefail

# =========================
# User settings
# =========================
GPU_ID="${GPU_ID:-0}"
SUBJECT="${SUBJECT:-algebra}"
MODEL_KEY="${MODEL_KEY:-deepseek15b}"

# Replace this with your local model path.
MODEL_PATH="${MODEL_PATH:-/path/to/your/model}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/${MODEL_KEY}}"

# =========================
# Optional settings
# =========================
DTYPE="${DTYPE:-bfloat16}"
DEVICE="${DEVICE:-cuda}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-8192}"
BATCH_SIZE="${BATCH_SIZE:-4}"
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-1}"

# =========================
# Paths
# =========================
SCRIPT_PATH="${REPO_ROOT}/cnr/collect_activations.py"

PAIRED_DATA="${OUTPUT_ROOT}/paired_data_${SUBJECT}_train/paired_data.jsonl"
OUT_DIR="${OUTPUT_ROOT}/activations_${SUBJECT}_train"
LOG_PATH="${OUT_DIR}/nohup.log"

# =========================
# Checks
# =========================
mkdir -p "${OUT_DIR}"

if [[ ! -f "${SCRIPT_PATH}" ]]; then
  echo "[ERROR] Script not found: ${SCRIPT_PATH}"
  exit 1
fi

if [[ ! -f "${PAIRED_DATA}" ]]; then
  echo "[ERROR] paired_data not found: ${PAIRED_DATA}"
  exit 1
fi

if [[ "${MODEL_PATH}" == "/path/to/your/model" ]]; then
  echo "[ERROR] Please set MODEL_PATH, e.g.:"
  echo "        MODEL_PATH=/path/to/Qwen2.5-7B bash scripts/collect_activations.sh"
  exit 1
fi

echo "========================================"
echo "GPU_ID          = ${GPU_ID}"
echo "MODEL_KEY       = ${MODEL_KEY}"
echo "SUBJECT         = ${SUBJECT}"
echo "MODEL_PATH      = ${MODEL_PATH}"
echo "REPO_ROOT       = ${REPO_ROOT}"
echo "OUTPUT_ROOT     = ${OUTPUT_ROOT}"
echo "PAIRED_DATA     = ${PAIRED_DATA}"
echo "OUT_DIR         = ${OUT_DIR}"
echo "LOG_PATH        = ${LOG_PATH}"
echo "========================================"

CMD=(
  python "${SCRIPT_PATH}"
  --model_path "${MODEL_PATH}"
  --paired_data "${PAIRED_DATA}"
  --out_dir "${OUT_DIR}"
  --dtype "${DTYPE}"
  --device "${DEVICE}"
  --max_seq_len "${MAX_SEQ_LEN}"
  --batch_size "${BATCH_SIZE}"
)

if [[ "${USE_CHAT_TEMPLATE}" == "1" ]]; then
  CMD+=(--use_chat_template)
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" nohup "${CMD[@]}" > "${LOG_PATH}" 2>&1 &

PID=$!
echo "[OK] Started."
echo "[OK] PID: ${PID}"
echo "[OK] Log: ${LOG_PATH}"