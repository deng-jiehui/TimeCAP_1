#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/disk/dengjiehui/conda/envs/TimeCAP38/bin/python}"
TIMEXL_ROOT="${TIMEXL_ROOT:-/disk/dengjiehui/Projects/TimeXL}"
DOTENV_PATH="${DOTENV_PATH:-${ROOT_DIR}/.env}"
RESULTS_DIR="${RESULTS_DIR:-${ROOT_DIR}/artifacts/baselines/timexl_full_remote}"
RUN_DIR="${ROOT_DIR}/artifacts/baselines/timexl_queue"
LOG_DIR="${RUN_DIR}/logs"
STATE_DIR="${RUN_DIR}/state"
NUM_WORKERS="${NUM_WORKERS:-2}"
SEED="${SEED:-2026}"
DATASETS_ENV="${DATASETS:-weather_hs weather_ny weather_sf finance_sp500 finance_nikkei healthcare_positive healthcare_mortality}"
TIMEXL_ARGS="${TIMEXL_ARGS:-}"
FORCE_DATASET_RERUN="${FORCE_DATASET_RERUN:-0}"
DATASET_MAX_ATTEMPTS="${DATASET_MAX_ATTEMPTS:-5}"
DATASET_RETRY_SLEEP_SEC="${DATASET_RETRY_SLEEP_SEC:-180}"

mkdir -p "${LOG_DIR}" "${STATE_DIR}" "${RESULTS_DIR}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing python executable: ${PYTHON_BIN}" >&2
  exit 1
fi

if [[ ! -d "${TIMEXL_ROOT}" ]]; then
  echo "Missing TimeXL repository: ${TIMEXL_ROOT}" >&2
  exit 1
fi

if [[ ! -f "${DOTENV_PATH}" ]]; then
  echo "Missing dotenv file: ${DOTENV_PATH}" >&2
  exit 1
fi

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  CUDA_VISIBLE_DEVICES="$(
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | sort -t, -k2 -n \
      | head -n 1 \
      | cut -d, -f1 \
      | tr -d ' '
  )"
  export CUDA_VISIBLE_DEVICES
fi

read -r -a DATASET_ARGS <<< "${DATASETS_ENV}"
read -r -a EXTRA_ARGS <<< "${TIMEXL_ARGS}"

cd "${ROOT_DIR}"

echo "TimeXL queue runner"
echo "  root_dir: ${ROOT_DIR}"
echo "  python: ${PYTHON_BIN}"
echo "  timexl_root: ${TIMEXL_ROOT}"
echo "  dotenv: ${DOTENV_PATH}"
echo "  results_dir: ${RESULTS_DIR}"
echo "  cuda_visible_devices: ${CUDA_VISIBLE_DEVICES:-cpu}"
echo "  num_workers: ${NUM_WORKERS}"
echo "  seed: ${SEED}"
echo "  datasets: ${DATASET_ARGS[*]}"
echo "  dataset_max_attempts: ${DATASET_MAX_ATTEMPTS}"
echo "  dataset_retry_sleep_sec: ${DATASET_RETRY_SLEEP_SEC}"
echo

for dataset in "${DATASET_ARGS[@]}"; do
  dataset_run_dir="${RESULTS_DIR}/${dataset}/seed${SEED}"
  summary_file="${dataset_run_dir}/summary.json"
  dataset_log="${LOG_DIR}/${dataset}_seed${SEED}.log"
  ok_file="${STATE_DIR}/${dataset}_seed${SEED}.ok"
  fail_file="${STATE_DIR}/${dataset}_seed${SEED}.fail"

  if [[ -f "${summary_file}" && "${FORCE_DATASET_RERUN}" != "1" ]]; then
    echo "[skip] ${dataset} already finished: ${summary_file}"
    touch "${ok_file}"
    rm -f "${fail_file}"
    continue
  fi

  echo "[start] ${dataset}"
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] dataset=${dataset} start" | tee -a "${dataset_log}"

  attempt=1
  while [[ "${attempt}" -le "${DATASET_MAX_ATTEMPTS}" ]]; do
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] dataset=${dataset} attempt=${attempt}/${DATASET_MAX_ATTEMPTS}" | tee -a "${dataset_log}"

    cmd=(
      "${PYTHON_BIN}" -u -m baselines.run_timexl_full_baseline
      --datasets "${dataset}"
      --timexl-root "${TIMEXL_ROOT}"
      --results-dir "${RESULTS_DIR}"
      --dotenv-path "${DOTENV_PATH}"
      --num-workers "${NUM_WORKERS}"
      --seed "${SEED}"
      "${EXTRA_ARGS[@]}"
    )

    if "${cmd[@]}" 2>&1 | tee -a "${dataset_log}"; then
      if [[ -f "${summary_file}" ]]; then
        echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] dataset=${dataset} success" | tee -a "${dataset_log}"
        touch "${ok_file}"
        rm -f "${fail_file}"
        break
      else
        echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] dataset=${dataset} missing summary_file=${summary_file}" | tee -a "${dataset_log}" >&2
      fi
    else
      status=$?
      echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] dataset=${dataset} failed status=${status}" | tee -a "${dataset_log}" >&2
    fi

    if [[ "${attempt}" -ge "${DATASET_MAX_ATTEMPTS}" ]]; then
      touch "${fail_file}"
      exit 1
    fi

    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] dataset=${dataset} retry_sleep_sec=${DATASET_RETRY_SLEEP_SEC}" | tee -a "${dataset_log}"
    sleep "${DATASET_RETRY_SLEEP_SEC}"
    attempt=$((attempt + 1))
  done
done

echo
echo "All queued datasets completed."
