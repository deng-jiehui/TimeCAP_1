#!/usr/bin/env bash
# ustc physical 0,1 map to logical 2,3. No substitution. A completed CUDA process can leave
# its previous utilization sample visible until the next driver refresh.
set -euo pipefail
physical=${1:?physical GPU required}
logical=${2:?logical GPU required}
case "$physical:$logical" in
    0:2|1:3) ;;
    *) echo "Disallowed physical/logical mapping $physical/$logical" >&2; exit 2 ;;
esac
for attempt in {1..12}; do
    sample=$(nvidia-smi -i "$physical" --query-gpu=index,name,memory.free,utilization.gpu --format=csv,noheader,nounits)
    apps=$(nvidia-smi -i "$physical" --query-compute-apps=pid --format=csv,noheader)
    echo "$(date -u +%FT%TZ) check $attempt physical,name,free-MiB,util-pct=[$sample] compute-pids=[${apps:-none}]"
    if [[ "$sample" == *$'\n'* ]] || ! awk -F, -v i="$physical" '
        NF==4 && $1 ~ /^[0-9]+$/ && $1==i && $2 ~ /^ *NVIDIA GeForce RTX 3090 *$/ &&
        $3 ~ /^ *[0-9]+ *$/ && $4 ~ /^ *[0-9]+ *$/ {valid=1} END{exit !valid}' <<< "$sample"; then
        echo "Unexpected GPU or telemetry, refusing to run" >&2
        exit 2
    fi
    if [[ -n "$apps" ]]; then
        echo "Physical GPU $physical has an active compute process, leaving it alone" >&2
        exit 1
    fi
    if awk -F, '$3+0>=22000 && $4+0<=5{good=1}END{exit !good}' <<< "$sample";then
        exit 0
    fi
    if ((attempt < 12));then sleep 1;fi
done
echo "No idle reading on physical GPU $physical during the handoff" >&2
exit 1
