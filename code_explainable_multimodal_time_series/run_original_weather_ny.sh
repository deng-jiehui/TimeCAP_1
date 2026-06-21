#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${ROOT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/disk/dengjiehui/conda/envs/TimeCAP38/bin/python}"
DOTENV_PATH="${DOTENV_PATH:-${PROJECT_ROOT}/.env}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LM_MODEL_PATH="${LM_MODEL_PATH:-${PROJECT_ROOT}/encoder/bert-base-cased}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

exec "${PYTHON_BIN}" "${ROOT_DIR}/run_original_weather_ny.py" \
  --python-bin "${PYTHON_BIN}" \
  --dotenv-path "${DOTENV_PATH}" \
  --cuda-visible-devices "${CUDA_VISIBLE_DEVICES}" \
  --lm-model-path "${LM_MODEL_PATH}" \
  "$@"
