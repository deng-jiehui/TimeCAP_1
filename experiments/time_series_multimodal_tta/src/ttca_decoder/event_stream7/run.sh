#!/usr/bin/env bash
# The inherited launcher restricts ustc physical RTX 3090 0/1 to CUDA indices 2/3.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
file="$1"
shift
[[ "$file" =~ ^[a-z_0-9]+\.py$ && -f "$here/$file" ]] || exit 2
for a in "$@"; do
  case "$a" in
    --physical=0|--physical=1) [[ "$file" = "act.py" || "$file" = "embed.py" || "$file" = "index_more.py" || "$file" = "passages.py" ]] || exit 2;;
    --physical*|--device*|--gpu*) exit 2;;
  esac
done
exec bash "$here/../event_delta7/run.sh" "$here/$file" "$@"
