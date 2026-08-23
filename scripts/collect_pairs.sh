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
SPLIT="${SPLIT:-train}"
MAX_QUESTIONS="${MAX_QUESTIONS:--1}"
N_SAMPLES="${N_SAMPLES:-4}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.9}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-8192}"
BATCH_SIZE="${BATCH_SIZE:-128}"
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-1}"

TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MIN_EXPANSION_RATIO="${MIN_EXPANSION_RATIO:-1.5}"

# If your script still expects --min_len_ratio, we keep the old argument name below.
MIN_LEN_RATIO="${MIN_LEN_RATIO:-${MIN_EXPANSION_RATIO}}"

# =========================
# Paths
# =========================
SCRIPT_PATH="${REPO_ROOT}/cnr/collect_paired_data.py"

OUT_DIR="${OUTPUT_ROOT}/paired_data_${SUBJECT}_${SPLIT}"
LOG_PATH="${OUT_DIR}/collect_pairs.log"

# =========================
# Checks
# =========================
mkdir -p "${OUT_DIR}"

if [[ ! -f "${SCRIPT_PATH}" ]]; then
  echo "[ERROR] Script not found: ${SCRIPT_PATH}"
  exit 1
fi

if [[ "${MODEL_PATH}" == "/path/to/your/model" ]]; then
  echo "[ERROR] Please set MODEL_PATH, e.g.:"
  echo "        MODEL_PATH=/path/to/model DATA_ROOT=/path/to/MATH bash scripts/collect_pairs.sh"
  exit 1
fi

if [[ "${DATA_ROOT}" == "/path/to/MATH" ]]; then
  echo "[ERROR] Please set DATA_ROOT, e.g.:"
  echo "        DATA_ROOT=/path/to/MATH bash scripts/collect_pairs.sh"
  exit 1
fi

echo "========================================"
echo "GPU_ID                 = ${GPU_ID}"
echo "MODEL_KEY              = ${MODEL_KEY}"
echo "SUBJECT                = ${SUBJECT}"
echo "SPLIT                  = ${SPLIT}"
echo "MODEL_PATH             = ${MODEL_PATH}"
echo "DATA_ROOT              = ${DATA_ROOT}"
echo "REPO_ROOT              = ${REPO_ROOT}"
echo "OUTPUT_ROOT            = ${OUTPUT_ROOT}"
echo "OUT_DIR                = ${OUT_DIR}"
echo "LOG_PATH               = ${LOG_PATH}"
echo "========================================"

CMD=(
  python "${SCRIPT_PATH}"
  --model_path "${MODEL_PATH}"
  --data_root "${DATA_ROOT}"
  --subjects "${SUBJECT}"
  --split "${SPLIT}"
  --max_questions "${MAX_QUESTIONS}"
  --n_samples "${N_SAMPLES}"
  --temperature "${TEMPERATURE}"
  --top_p "${TOP_P}"
  --max_new_tokens "${MAX_NEW_TOKENS}"
  --batch_size "${BATCH_SIZE}"
  --tensor_parallel_size "${TENSOR_PARALLEL_SIZE}"
  --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION}"
  --max_model_len "${MAX_MODEL_LEN}"
  --min_len_ratio "${MIN_LEN_RATIO}"
  --out_dir "${OUT_DIR}"
)

if [[ "${USE_CHAT_TEMPLATE}" == "1" ]]; then
  CMD+=(--use_chat_template)
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" nohup "${CMD[@]}" > "${LOG_PATH}" 2>&1 &

PID=$!
echo "[OK] Started."
echo "[OK] PID: ${PID}"
echo "[OK] Log: ${LOG_PATH}"