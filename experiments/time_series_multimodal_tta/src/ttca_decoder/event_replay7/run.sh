#!/usr/bin/env bash
# On ustc the shared launcher maps physical RTX 3090 0/1 to CUDA 2/3 and hides all GPUs for CPU runs.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
app="${1:?enter program name}"
shift
[[ "$app" =~ ^[a-z_0-9]+\.py$ && -f "$here/$app" ]] || exit 2
count=0
for arg in "$@";do
 case "$arg" in
 --physical=0|--physical=1) count=$((count+1));;
 --physical*|--device*|--gpu*) exit 2;;
 esac
done
((count <= 1)) || exit 2
exec bash "$here/../event_delta7/run.sh" "$here/$app" "$@"
