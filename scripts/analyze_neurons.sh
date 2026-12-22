#!/usr/bin/env bash
set -euo pipefail

# =========================
# User settings
# =========================
GPU_ID="${GPU_ID:-0}"
SUBJECT="${SUBJECT:-algebra}"

# Model/output namespace, e.g. deepseek15b or qwen25_7b
MODEL_KEY="${MODEL_KEY:-deepseek15b}"

# Repository root: default to the parent directory of scripts/
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

# All intermediate and final outputs
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/${MODEL_KEY}}"

# =========================
# Neuron scoring settings
# =========================
ACT_STAT="${ACT_STAT:-fused}"
TOP_K_PER_LAYER="${TOP_K_PER_LAYER:-50}"
TOP_K_LAYERS="${TOP_K_LAYERS:--1}"
TEST_NAME="${TEST_NAME:-ttest}"

MIN_MEAN_DELTA="${MIN_MEAN_DELTA:-0.01}"
MIN_PAIRED_D="${MIN_PAIRED_D:-0.20}"
MIN_CONSISTENCY="${MIN_CONSISTENCY:-0.65}"
P_THRESHOLD="${P_THRESHOLD:-0.05}"

BOOTSTRAP_RUNS="${BOOTSTRAP_RUNS:-0}"
MIN_SELECT_FREQ="${MIN_SELECT_FREQ:-0.30}"

# Set to 1 to save plots.
PLOT="${PLOT:-1}"

# =========================
# Paths
# =========================
SCRIPT_PATH="${REPO_ROOT}/cnr/analyze_neurons.py"

ACT_DIR="${OUTPUT_ROOT}/activations_${SUBJECT}_train/activations"
PAIRED_DATA="${OUTPUT_ROOT}/paired_data_${SUBJECT}_train/paired_data.jsonl"
OUT_DIR="${OUTPUT_ROOT}/analyze_${SUBJECT}_train"
LOG_PATH="${OUT_DIR}/nohup.log"

# =========================
# Checks
# =========================
mkdir -p "${OUT_DIR}"

if [[ ! -f "${SCRIPT_PATH}" ]]; then
  echo "[ERROR] Script not found: ${SCRIPT_PATH}"
  exit 1
fi

if [[ ! -d "${ACT_DIR}" ]]; then
  echo "[ERROR] act_dir not found: ${ACT_DIR}"
  exit 1
fi

if [[ ! -f "${PAIRED_DATA}" ]]; then
  echo "[ERROR] paired_data not found: ${PAIRED_DATA}"
  exit 1
fi

echo "========================================"
echo "GPU_ID             = ${GPU_ID}"
echo "MODEL_KEY          = ${MODEL_KEY}"
echo "SUBJECT            = ${SUBJECT}"
echo "REPO_ROOT          = ${REPO_ROOT}"
echo "OUTPUT_ROOT        = ${OUTPUT_ROOT}"
echo "ACT_DIR            = ${ACT_DIR}"
echo "PAIRED_DATA        = ${PAIRED_DATA}"
echo "OUT_DIR            = ${OUT_DIR}"
echo "LOG_PATH           = ${LOG_PATH}"
echo "========================================"

CMD=(
  python "${SCRIPT_PATH}"
  --act_dir "${ACT_DIR}"
  --paired_data "${PAIRED_DATA}"
  --out_dir "${OUT_DIR}"
  --act_stat "${ACT_STAT}"
  --top_k_per_layer "${TOP_K_PER_LAYER}"
  --top_k_layers "${TOP_K_LAYERS}"
  --test_name "${TEST_NAME}"
  --min_mean_delta "${MIN_MEAN_DELTA}"
  --min_paired_d "${MIN_PAIRED_D}"
  --min_consistency "${MIN_CONSISTENCY}"
  --p_threshold "${P_THRESHOLD}"
  --bootstrap_runs "${BOOTSTRAP_RUNS}"
  --min_select_freq "${MIN_SELECT_FREQ}"
)

# Inherit Eq. (4) defaults from Python. Forward only explicit overrides.
for key in mean_delta paired_d consistency pvalue length_corr; do
  var="W_${key^^}"
  if [[ -n "${!var:-}" ]]; then
    CMD+=("--w_${key}=${!var}")
  fi
done

if [[ "${PLOT}" == "1" ]]; then
  CMD+=(--plot)
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" nohup "${CMD[@]}" > "${LOG_PATH}" 2>&1 &

PID=$!
echo "[OK] Started."
echo "[OK] PID: ${PID}"
echo "[OK] Log: ${LOG_PATH}"
