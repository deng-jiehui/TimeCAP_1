#!/usr/bin/env bash
# Physical RTX 3090 0/1 only, remapped to logical 2/3 respectively by event_delta7.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
file="$1"; shift
[[ "$file" =~ ^[a-z_0-9]+\.py$ && -f "$here/$file" ]] || exit 2
for arg in "$@"; do
  case "$arg" in
    --physical=0|--physical=1) [[ "$file" == window_vectors.py || "$file" == window_model.py ]] || exit 2;;
    --physical*|--gpu*|--device*) exit 2;;
  esac
done
exec bash "$here/../event_delta7/run.sh" "$here/$file" "$@"
