#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/disk/dengjiehui/conda/envs/TimeCAP38/bin/python}"
LOG_DIR="${ROOT_DIR}/artifacts/baselines/timexl_queue/logs"
INTERVAL_SEC="${INTERVAL_SEC:-20}"

while true; do
  clear
  "${PYTHON_BIN}" "${ROOT_DIR}/baselines/monitor_timexl_progress.py"
  echo
  echo "latest_log_tail:"
  latest_log="$(ls -t "${LOG_DIR}"/*.log 2>/dev/null | head -n 1 || true)"
  if [[ -n "${latest_log}" ]]; then
    echo "  file: ${latest_log}"
    tail -n 20 "${latest_log}"
  else
    echo "  no queue log yet"
  fi
  echo
  echo "refreshing in ${INTERVAL_SEC}s, press Ctrl-C to stop"
  sleep "${INTERVAL_SEC}"
done
