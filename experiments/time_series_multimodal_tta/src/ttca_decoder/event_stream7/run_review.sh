#!/usr/bin/env bash
# ustc physical RTX 3090 0,1 -> CUDA 2,3 respectively. Each worker uses one verified card.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)/runs_timecap_ttca/timecap_event_stream7_qwen35_9b_h64_b2_tok48_s2022-26"
card="$1"
case "$card" in
  0) logical=2; sequence=(counter branch refine);;
  1) logical=3; sequence=(cold first adapt);;
  *) exit 2;;
esac
[[ -f "$root/plan.json" && ! -e "$root/freeze/complete.json" && ! -e "$root/assessment/complete.json" ]]
exec 8>"$root/logs/worker_$card.lock"
flock -n 8
probe_card(){
    local status
    status="$(nvidia-smi -i "$card" --query-gpu=index,name,uuid,memory.free,utilization.gpu --format=csv,noheader,nounits)"
    printf '%s physical %s logical %s %s\n' "$(date -u +%FT%TZ)" "$card" "$logical" "$status"
    awk -F, -v card="$card" '{if($1!=card||$2!~/RTX 3090/||($4+0)<22000||($5+0)>5)exit 1}' <<< "$status"
    [[ -z "$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader,nounits)" ]]
}
stage(){
    local command="$1" name="$2" log
    log="$root/logs/review_$1_$2"
    if [[ -s "$log.ok" ]]; then return; fi
    probe_card
    if bash "$here/run.sh" "$command.py" "$name" review "--physical=$card" >> "$log.log" 2>&1; then
       date -u +%FT%TZ > "$log.ok"
       tail -n 1 "$log.log"
    else
       tail -n 12 "$log.log" >&2
       exit 1
    fi
}
for item in "${sequence[@]}";do
    stage act "$item"
    (
        flock 9
        stage embed "$item"
    ) 9>"$root/vectors/worker.lock"
done
