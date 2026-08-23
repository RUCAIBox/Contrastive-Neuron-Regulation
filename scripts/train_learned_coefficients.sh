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
# Training settings
# =========================
DEV_RATIO="${DEV_RATIO:-0.1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-2}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-2}"
REG_LAMBDA="${REG_LAMBDA:-1e-3}"
ALPHA_INIT="${ALPHA_INIT:-0.5}"
ALPHA_MIN="${ALPHA_MIN:-0}"
ALPHA_MAX="${ALPHA_MAX:-1}"
FACTOR_MODE="${FACTOR_MODE:-per_neuron}"
MAX_LENGTH="${MAX_LENGTH:-8192}"

QUESTION_COL="${QUESTION_COL:-problem}"
ANSWER_COL="${ANSWER_COL:-solution}"

BF16="${BF16:-1}"

# =========================
# Paths
# =========================
SCRIPT_PATH="${REPO_ROOT}/cnr/train_neuron_factors.py"

TOP_NEURONS_JSON="${OUTPUT_ROOT}/analyze_${SUBJECT}_train/top_neurons_positive.json"
TRAIN_PARQUET="${DATA_ROOT}/${SUBJECT}/train-00000-of-00001.parquet"

OUT_DIR="${OUTPUT_ROOT}/tune_factors_${SUBJECT}_perneuron"
LOG_PATH="${OUT_DIR}/train.log"

# =========================
# Checks
# =========================
mkdir -p "${OUT_DIR}"

if [[ ! -f "${SCRIPT_PATH}" ]]; then
  echo "[ERROR] Script not found: ${SCRIPT_PATH}"
  exit 1
fi

if [[ ! -f "${TOP_NEURONS_JSON}" ]]; then
  echo "[ERROR] top_neurons json not found: ${TOP_NEURONS_JSON}"
  exit 1
fi

if [[ ! -f "${TRAIN_PARQUET}" ]]; then
  echo "[ERROR] train parquet not found: ${TRAIN_PARQUET}"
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
echo "GPU_ID          = ${GPU_ID}"
echo "MODEL_KEY       = ${MODEL_KEY}"
echo "SUBJECT         = ${SUBJECT}"
echo "MODEL_PATH      = ${MODEL_PATH}"
echo "DATA_ROOT       = ${DATA_ROOT}"
echo "REPO_ROOT       = ${REPO_ROOT}"
echo "OUTPUT_ROOT     = ${OUTPUT_ROOT}"
echo "TOP_NEURONS     = ${TOP_NEURONS_JSON}"
echo "TRAIN_PARQUET   = ${TRAIN_PARQUET}"
echo "OUT_DIR         = ${OUT_DIR}"
echo "LOG_PATH        = ${LOG_PATH}"
echo "========================================"

CMD=(
  python "${SCRIPT_PATH}"
  --model_path "${MODEL_PATH}"
  --top_neurons_json "${TOP_NEURONS_JSON}"
  --train_parquet "${TRAIN_PARQUET}"
  --out_dir "${OUT_DIR}"
  --question_col "${QUESTION_COL}"
  --answer_col "${ANSWER_COL}"
  --dev_ratio "${DEV_RATIO}"
  --batch_size "${TRAIN_BATCH_SIZE}"
  --eval_batch_size "${EVAL_BATCH_SIZE}"
  --epochs "${EPOCHS}"
  --lr "${LR}"
  --reg_lambda "${REG_LAMBDA}"
  --alpha_init "${ALPHA_INIT}"
  --alpha_min "${ALPHA_MIN}"
  --alpha_max "${ALPHA_MAX}"
  --factor_mode "${FACTOR_MODE}"
  --max_length "${MAX_LENGTH}"
)

if [[ "${BF16}" == "1" ]]; then
  CMD+=(--bf16)
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" nohup "${CMD[@]}" > "${LOG_PATH}" 2>&1 &

PID=$!
echo "[OK] Started."
echo "[OK] PID: ${PID}"
echo "[OK] Log: ${LOG_PATH}"