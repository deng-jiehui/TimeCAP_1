#!/usr/bin/env bash
# ustc physical 0/1 map to CUDA 2/3. Delegate mapping to the checked 9B launcher.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
case "${1:-}" in
  collect_bodies.py|canonical.py|weekly.py|print_editions.py|raw_bodies.py|make_index.py|baseline.py|check_free.py|study.py|evaluate_free.py|verify_free.py) cmd="$1";shift;;
  *) echo 'unknown method';exit 2;;
esac
for arg in "$@";do
  case "$arg" in
    --physical=0|--physical=1) [[ "$cmd" = study.py ]] || exit 2;;
    --physical*|--gpu*|--device*) exit 2;;
  esac
done
exec bash "$here/../event_delta7/run.sh" "$here/$cmd" "$@"
