#!/usr/bin/env bash
# Physical 0/1 are RTX 3090, mapped by the shared launcher to logical 2/3.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
file="$1"
shift
[[ "$file" =~ ^[a-z_0-9]+\.py$ && -f "$here/$file" ]] || exit 2
for arg in "$@"; do
  case "$arg" in
    --physical=0|--physical=1) [[ "$file" == retrieval_train.py || "$file" == retrieval_infer.py || "$file" == news_vectors.py || "$file" == news_writer.py || "$file" == news_reader.py || "$file" == news_proof.py ]] || exit 2;;
    --physical*|--gpu*|--device*) exit 2;;
  esac
done
exec bash "$here/../event_delta7/run.sh" "$here/$file" "$@"
