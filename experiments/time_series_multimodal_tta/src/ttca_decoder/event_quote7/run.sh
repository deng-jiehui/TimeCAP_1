#!/usr/bin/env bash
# ustc permits only physical RTX 3090 0 and 1, mapped to CUDA 2 and 3 in event_delta7.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
file="$1"; shift
[[ "$file" == evidence_pairs.py || "$file" == citation.py || "$file" == report.py ]] || exit 2
for arg in "$@"; do
  case "$arg" in
    --physical=0|--physical=1) [[ "$file" == "citation.py" ]] || exit 2;;
    --physical*|--gpu*|--device*) exit 2;;
  esac
done
exec bash "$here/../event_delta7/run.sh" "$here/$file" "$@"
