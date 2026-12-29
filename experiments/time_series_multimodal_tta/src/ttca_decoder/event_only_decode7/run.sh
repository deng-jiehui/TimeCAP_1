#!/usr/bin/env bash
# This replay is CPU-only. No language model generation.
set -euo pipefail
M=$(cd "$(dirname "$0")" && pwd)
D=$(dirname "$M")
U="$(dirname "$(dirname "$D")")/runs_timecap_ttca"
PS="$D/paper_search7"
J="$U/timecap_event_search7_qwen35_9b_h64_b2_tok48_s2022-26/implementation"
C=/disk/dengjiehui/.cache/timecap-research
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$D/event_only7:$J:$D/event_small7:$PS/text_study:$PS/probes:$PS/current:$PS:$D/paper_active7:$D/active7:$D/search7:$D/recovery7:$D/revision7:$D/evid7:$D/dist7:$D/asof7:$D:$C/timecap_q354_lib:$C/timecap_search7_py311:$PS/report:$D/search11/report:$D/event_route7"
P=/disk/dengjiehui/conda/envs/TimeCAP38/bin/python
case "${1:-run}" in
  run) "$P" -u "$M/replay.py" && "$P" -u "$M/paired.py" ;;
  prepare|freeze) "$P" -u "$M/replay.py" "$1" ;;
  score) "$P" -u "$M/paired.py" ;;
  *) exit 2 ;;
esac
