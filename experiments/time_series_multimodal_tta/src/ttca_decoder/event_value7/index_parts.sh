#!/usr/bin/env bash
# Each indexing stage starts in a fresh process. On ustc only physical 0/1 map to CUDA 2/3.
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
case "$1" in
    0) physical=0;logical=2;;
    1) physical=1;logical=3;;
    *) echo 'Only physical RTX 3090 0/1 are available for this project' >&2;exit 2;;
esac
shift
(( $# >= 1 )) || exit 2
for part in "$@";do
    case "$part" in
        fit_docs|cal_docs|review_docs|fit_queries|cal_queries|review_queries) ;;
        *) exit 2;;
    esac
    bash "$dir/../event_replay7/ready_gpu.sh" "$physical" "$logical"
    CUDA_VISIBLE_DEVICES=$logical bash "$dir/run.sh" value_index.py "$part" --physical="$physical"
done
