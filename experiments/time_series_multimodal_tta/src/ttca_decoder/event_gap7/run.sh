#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# No device argument is forwarded. The shared runner sets CPU-only mode and one thread.
case "$*" in
  audit|verify) exec bash "$here/../event_delta7/run.sh" "$here/audit_gap.py" "$1" ;;
  test) exec bash "$here/../event_delta7/run.sh" "$here/test_gap.py" ;;
  *) echo "Usage: bash run.sh audit|test|verify" >&2; exit 2 ;;
esac
