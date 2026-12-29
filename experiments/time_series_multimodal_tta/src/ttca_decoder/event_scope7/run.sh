#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
case "${1:-}" in
  audit_scope.py|scope_preflight.py|test_scope.py|issue_scope.py|score_scope.py|verify_scope.py) cmd="$1"; shift ;;
  *) echo "Use audit_scope.py, scope_preflight.py, test_scope.py, issue_scope.py, score_scope.py or verify_scope.py" >&2; exit 2;;
esac
for arg in "$@";do
  case "$arg" in --physical*|--gpu*|--device*) echo 'CPU only' >&2; exit 2;; esac
done
exec bash "$here/../event_delta7/run.sh" "$here/$cmd" "$@"
