#!/usr/bin/env bash
# Run after acquisition, the frozen routine refit and first 9B queries. Never overwrites a stage.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$(dirname "$(dirname "$(dirname "$here")")")/runs_timecap_ttca/timecap_event_free7_qwen35_9b_h64_b2_tok48_s2022-26"
card="$1"
other="${2:-}"
case "$card" in
  0|1) ;;
  *) echo 'Only physical RTX 3090 0 or 1 on ustc.' >&2; exit 2;;
esac
if [[ -n "$other" ]]; then
  [[ "$card" != "$other" && ( "$other" = 0 || "$other" = 1 ) ]] || exit 2
fi
exec 8>>"$out/.pipeline"
flock -n 8 || exit 3
mkdir -p "$out/logs"
stage() {
  local name="$1"
  shift
  printf '%s %s\n' "$(date -u +%FT%TZ)" "$name"
  bash "$here/run.sh" "$@" 2>&1 | tee -a "$out/logs/$name.log"
}
cardcheck() {
  # run.sh maps physical 0 -> CUDA 2 and physical 1 -> CUDA 3.
  # The Python entry point checks load, UUID, card type and processes before model load.
  nvidia-smi -i "$1" --query-gpu=index,name,memory.free,utilization.gpu --format=csv
  nvidia-smi -i "$1" --query-compute-apps=pid,used_gpu_memory --format=csv
}
unused() {
  local facts
  facts=$(nvidia-smi -i "$1" --query-gpu=name,memory.free,utilization.gpu --format=csv,noheader,nounits)
  [[ -z "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader)" ]] &&
    awk -F, '$1 ~ /RTX 3090$/ && $2+0 >= 22000 && $3+0 <= 5 {ok=1} END{exit !ok}' <<< "$facts"
}
stage corpus make_index.py build
cardcheck "$card"
stage anchors study.py encode "--physical=$card"
stage lock check_free.py lock
cardcheck "$card"
if [[ -n "$other" ]] && unused "$other" && unused "$card"; then
  cardcheck "$other"
  stage follow0 study.py retrieve --part=0 "--physical=$card" &
  job0=$!
  stage follow1 study.py retrieve --part=1 "--physical=$other" &
  job1=$!
  result=0
  wait "$job0" || result=1
  wait "$job1" || result=1
  [[ "$result" = 0 ]] || exit 4
else
  stage follow study.py retrieve "--physical=$card"
fi
stage freeze evaluate_free.py freeze
stage score evaluate_free.py score
stage verify verify_free.py
printf '%s done\n' "$(date -u +%FT%TZ)"
