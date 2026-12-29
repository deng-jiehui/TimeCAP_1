#!/usr/bin/env bash
# Physical 0/1 on ustc are RTX 3090, remapped to CUDA 2/3 by the common launcher.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
file="$1"; shift
[[ "$file" =~ ^[a-z_0-9]+\.py$ && -f "$here/$file" ]] || exit 2
for arg in "$@"; do
  case "$arg" in
    --physical=0|--physical=1) [[ "$file" == "index_facts.py" || "$file" == "check_claims.py" || "$file" == "ask_facts.py" || "$file" == "clock_query.py" || "$file" == "claim_extras.py" || "$file" == "clock_vectors.py" ]] || exit 2;;
    --physical*|--gpu*|--device*) exit 2;;
  esac
done
exec bash "$here/../event_delta7/run.sh" "$here/$file" "$@"
