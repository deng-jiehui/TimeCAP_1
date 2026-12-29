#!/usr/bin/env bash
# ustc physical 0,1 -> logical 2,3 only. CPU by default.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
file="$1"; shift
[[ "$file" =~ ^[a-z_0-9]+\.py$ && -f "$here/$file" ]] || exit 2
for arg in "$@";do
  case "$arg" in
    --physical=0|--physical=1) [[ "$file" == "encode_changes.py" || "$file" == "requests9.py" ]] || exit 2;;
    --physical*|--gpu*|--device*) exit 2;;
  esac
done
exec bash "$here/../event_delta7/run.sh" "$here/$file" "$@"
