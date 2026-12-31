#!/usr/bin/env bash
# A single finite, resumable training experiment. Requires index, fitting queries and registered protocols.
# Two parallel GPU streams. No GPU substitution, scheduled jobs, repeated scoring or test entry.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
runner="$here/run.sh"
study="$(cd "$here/../../.." && pwd)/runs_timecap_ttca/timecap_event_replay7_qwen35_9b_lora_r8_lr2e4_b2_tok48_s2022-26"
logs="$study/logs"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
test -s "$study/index/documents.json"
test -s "$study/questions/fit/different.json"
test -s "$study/generation/joint.json"
mkdir -p "$logs"
exec 7>"$study/finish.lock"
flock -n 7
label="$(date -u +%Y%m%dT%H%M%SZ)_$$"
root="$logs/finish_$label"
exec > >(tee -a "$root.log") 2>&1
date -u +"%FT%TZ process $$" > "$root.started"
trap 'rc=$?; if ((rc));then date -u +"%FT%TZ exit=$rc" > "$root.error"; fi' EXIT

gpu() {
    local physical="$1" logical
    shift
    case "$physical" in
        0) logical=2 ;;
        1) logical=3 ;;
        *) return 2 ;;
    esac
    echo "$(date -u +%FT%TZ)" "GPU $physical" "$@"
    nvidia-smi -i "$physical" --query-gpu=index,name,memory.free,utilization.gpu --format=csv,noheader,nounits |
      awk -F, -v i="$physical" '$1==i && $2~/RTX 3090/ && $3+0>=22000 && $4+0<=5{good=1}END{exit !good}'
    test -z "$(nvidia-smi -i "$physical" --query-compute-apps=pid --format=csv,noheader)"
    CUDA_VISIBLE_DEVICES="$logical" bash "$runner" "$@" --physical="$physical"
}

cpu() {
    echo "$(date -u +%FT%TZ)" "CPU" "$@"
    bash "$runner" "$@"
}

fit_stream() {
    echo "$(date -u +%FT%TZ) 0: joining current fit via file lock"
    flock -s "$study/pipeline-fit.lock" true
    if [[ ! -s "$study/weights/complete.json" ]]; then
        bash "$here/stage.sh" fit 0
    fi
    test -s "$study/weights/complete.json"
    flock -s "$logs/initial_cal.lock" true
    test -s "$study/questions/calibrate/different.json"
    if [[ ! -s "$study/calibration/selected.json" ]];then
        bash "$here/stage.sh" calibrate 0
    fi
    test -s "$study/calibration/selected.json"
    if [[ ! -s "$study/generation/written.json" ]];then
        gpu 0 write_direct.py generate --seeds 2022 2024
    fi
    date -u > "$root.fit.ok"
}

replay_stream() {
    echo "$(date -u +%FT%TZ) 1: joining current proposals via file lock"
    flock -s "$logs/initial_cal.lock" true
    if [[ ! -s "$study/questions/calibrate/different.json" ]]; then
        gpu 1 replay_propose.py calibrate
    fi
    if [[ ! -s "$study/questions/replay/different.json" ]]; then
        gpu 1 replay_propose.py replay
    fi
    test -s "$study/weights/complete.json"
    if [[ ! -s "$study/checks/replay.json" ]]; then
        bash "$here/stage.sh" replay 1
    fi
    test -s "$study/evidence/replay.json"
    if [[ ! -s "$study/generation/written.json" ]];then
        gpu 1 write_direct.py generate --seeds 2026
    fi
    date -u > "$root.replay.ok"
}

if [[ ! -s "$study/generation/frozen.json" ]]; then
    echo "Branch logs $root.fit.log and $root.replay.log"
    ( trap - EXIT; fit_stream ) > "$root.fit.log" 2>&1 &
    fit_pid=$!
    ( trap - EXIT; replay_stream ) > "$root.replay.log" 2>&1 &
    replay_pid=$!
    code=0
    wait "$fit_pid" || { code=1; tail -22 "$root.fit.log"; }
    wait "$replay_pid" || { code=1; tail -22 "$root.replay.log"; }
    ((code==0)) || exit "$code"
    test -s "$root.fit.ok" && test -s "$root.replay.ok"
    if [[ ! -s "$study/index/direct.json" ]];then
        gpu 0 read_direct.py embed
    fi
    cpu read_direct.py search
    if [[ ! -s "$study/generation/reading.json" ]];then
        gpu 0 read_direct.py read
    fi
    cpu read_direct.py freeze
fi
cpu replay_predict.py freeze
cpu joint_replay.py score
cpu joint_replay.py check
cpu replay_table.py
test -s "$study/ablation.md"
date -u > "$root.ok"
echo "$(date -u +%FT%TZ) verified and complete" "$study/ablation.md"
