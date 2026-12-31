#!/usr/bin/env bash
# Execute one replay phase. No polling, scheduler or card fallback.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
runner="$here/run.sh"
study="$(cd "$here/../../.." && pwd)/runs_timecap_ttca/timecap_event_replay7_qwen35_9b_lora_r8_lr2e4_b2_tok48_s2022-26"
phase="${1:-}"
physical="${2:-}"
[[ "$phase" == fit || "$phase" == calibrate || "$phase" == replay ]] || exit 2
case "$physical" in
    0) logical=2 ;;
    1) logical=3 ;;
    *) exit 2 ;;
esac
test -s "$study/index/documents.json"
test -s "$study/questions/$phase/different.json"
test -s "$study/reference.json"
test ! -e "$study/frozen.json"
exec 8>"$study/pipeline-$phase.lock"
flock -n 8
run_cpu() {
    echo "$(date -u +%FT%TZ)" "CPU" "$@"
    bash "$runner" "$@"
}
run_gpu() {
    # ustc physical 0/1 -> logical 2/3. A new process also rechecks hardware and UUID before loading.
    echo "$(date -u +%FT%TZ)" "GPU $physical" "$@"
    nvidia-smi -i "$physical" --query-gpu=index,name,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F, -v i="$physical" '$1==i && $2~/RTX 3090/ && $3+0>=22000 && $4+0<=5{good=1}END{exit !good}'
    test -z "$(nvidia-smi -i "$physical" --query-compute-apps=pid --format=csv,noheader)"
    CUDA_VISIBLE_DEVICES="$logical" bash "$runner" "$@" --physical="$physical"
}
run_gpu replay_retrieve.py embed "$phase"
if [[ "$phase" != fit ]];then
    run_gpu replay_lora.py "$phase"
    run_cpu replay_language.py "$phase" chosen
fi
run_cpu replay_retrieve.py search "$phase"
run_gpu replay_read.py "$phase"
run_cpu replay_audit.py "$phase"
case "$phase" in
    fit)
        run_cpu replay_feedback.py
        run_gpu replay_lora.py fit ;;
    calibrate)
        run_cpu replay_predict.py calibrate ;;
    replay)
        if [[ ! -f "$study/generation/plan.json" ]];then
            run_cpu replay_predict.py freeze
        fi ;;
esac
echo "$(date -u +%FT%TZ)" "completed $phase"
