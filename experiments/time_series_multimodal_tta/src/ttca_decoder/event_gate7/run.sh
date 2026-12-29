#!/usr/bin/env bash
# CPU only. Reuse the exact imports and single-threaded environment of the frozen 9B study.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
for arg in "$@"; do
  case "$arg" in --physical*|--gpu*|--device*) echo "CPU replay only" >&2; exit 2;; esac
done
case "${1:-}" in audit.py|replay.py|evaluate.py|report.py|test_gate.py) main="$1";shift;; *) echo "Use audit.py, replay.py, evaluate.py, report.py or test_gate.py" >&2; exit 2;; esac
exec bash "$here/../event_delta7/run.sh" "$here/$main" "$@"
