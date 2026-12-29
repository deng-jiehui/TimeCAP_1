#!/usr/bin/env bash
# ustc physical 0 and 1 (RTX 3090) map to CUDA indices 2 and 3 in event_delta7.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
file="$1"; shift
[[ "$file" =~ ^[a-z_0-9]+\.py$ && -f "$here/$file" ]] || exit 2
for arg in "$@"; do
  case "$arg" in
    --physical=0|--physical=1) [[ "$file" == change_model.py || "$file" == change_vectors.py || "$file" == change_request.py || "$file" == lesson_review.py || "$file" == experience_prompt.py ]] || exit 2;;
    --physical*|--gpu*|--device*) exit 2;;
  esac
done
exec bash "$here/../event_delta7/run.sh" "$here/$file" "$@"
