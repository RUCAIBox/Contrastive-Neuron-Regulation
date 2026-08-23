#!/usr/bin/env bash
set -euo pipefail

# =========================
# User settings
# =========================
GPU_ID="${GPU_ID:-0}"
SUBJECT="${SUBJECT:-algebra}"
MODEL_KEY="${MODEL_KEY:-deepseek15b}"

# Replace these with your local paths.
MODEL_PATH="${MODEL_PATH:-/path/to/your/model}"
DATA_ROOT="${DATA_ROOT:-/path/to/MATH}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/${MODEL_KEY}}"

# =========================
# Optional settings
# =========================
SPLIT="${SPLIT:-test}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-8192}"
BATCH_SIZE="${BATCH_SIZE:-128}"

SAVE_PER_SAMPLE="${SAVE_PER_SAMPLE:-1}"
RUN_BASELINE="${RUN_BASELINE:-0}"
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-1}"

# =========================
# Paths
# =========================
SCRIPT_PATH="${REPO_ROOT}/cnr/eval_learned_cnr.py"

LEARNED_ALPHA_JSON="${OUTPUT_ROOT}/tune_factors_${SUBJECT}_perneuron/best_alpha.json"
ACT_DIR="${OUTPUT_ROOT}/activations_${SUBJECT}_train/activations"

OUT_DIR="${OUTPUT_ROOT}/eval_${SUBJECT}_${SPLIT}_learned_cnr"
LOG_PATH="${OUT_DIR}/nohup.log"

# =========================
# Checks
# =========================
mkdir -p "${OUT_DIR}"

if [[ ! -f "${SCRIPT_PATH}" ]]; then
  echo "[ERROR] Script not found: ${SCRIPT_PATH}"
  exit 1
fi

if [[ ! -f "${LEARNED_ALPHA_JSON}" ]]; then
  echo "[ERROR] learned alpha json not found: ${LEARNED_ALPHA_JSON}"
  exit 1
fi

if [[ ! -d "${ACT_DIR}" ]]; then
  echo "[ERROR] act_dir not found: ${ACT_DIR}"
  exit 1
fi

if [[ "${MODEL_PATH}" == "/path/to/your/model" ]]; then
  echo "[ERROR] Please set MODEL_PATH."
  exit 1
fi

if [[ "${DATA_ROOT}" == "/path/to/MATH" ]]; then
  echo "[ERROR] Please set DATA_ROOT."
  exit 1
fi

echo "========================================"
echo "GPU_ID              = ${GPU_ID}"
echo "MODEL_KEY           = ${MODEL_KEY}"
echo "SUBJECT             = ${SUBJECT}"
echo "MODEL_PATH          = ${MODEL_PATH}"
echo "DATA_ROOT           = ${DATA_ROOT}"
echo "REPO_ROOT           = ${REPO_ROOT}"
echo "OUTPUT_ROOT         = ${OUTPUT_ROOT}"
echo "LEARNED_ALPHA_JSON  = ${LEARNED_ALPHA_JSON}"
echo "ACT_DIR             = ${ACT_DIR}"
echo "OUT_DIR             = ${OUT_DIR}"
echo "LOG_PATH            = ${LOG_PATH}"
echo "========================================"

CMD=(
  python "${SCRIPT_PATH}"
  --model_path "${MODEL_PATH}"
  --data_root "${DATA_ROOT}"
  --subjects "${SUBJECT}"
  --split "${SPLIT}"
  --learned_alpha_json "${LEARNED_ALPHA_JSON}"
  --act_dir "${ACT_DIR}"
  --tensor_parallel_size "${TENSOR_PARALLEL_SIZE}"
  --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION}"
  --max_model_len "${MAX_MODEL_LEN}"
  --max_new_tokens "${MAX_NEW_TOKENS}"
  --batch_size "${BATCH_SIZE}"
  --out_dir "${OUT_DIR}"
)

if [[ "${SAVE_PER_SAMPLE}" == "1" ]]; then
  CMD+=(--save_per_sample)
fi

if [[ "${RUN_BASELINE}" == "1" ]]; then
  CMD+=(--run_baseline)
fi

if [[ "${USE_CHAT_TEMPLATE}" == "1" ]]; then
  CMD+=(--use_chat_template)
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" nohup "${CMD[@]}" > "${LOG_PATH}" 2>&1 &

PID=$!
echo "[OK] Started."
echo "[OK] PID: ${PID}"
echo "[OK] Log: ${LOG_PATH}"