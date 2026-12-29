#!/usr/bin/env bash
# ustc physical 0,1,2,3 -> logical 2,3,0,1. Only the first two are RTX 3090.
set -euo pipefail
cd "$(dirname "$0")"
D=$(dirname "$PWD")
U="$(dirname "$(dirname "$D")")/runs_timecap_ttca"
C=/disk/dengjiehui/.cache/timecap-research
PS="$D/paper_search7"
J="$U/timecap_event_search7_qwen35_9b_h64_b2_tok48_s2022-26/implementation"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=2026 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD:$D/event_policy7:$D/event_only7:$J:$D/event_small7:$PS/text_study:$PS/probes:$PS/current:$PS:$D/paper_active7:$D/active7:$D/search7:$D/recovery7:$D/revision7:$D/evid7:$D/dist7:$D/asof7:$D:$C/timecap_q354_lib:$C/timecap_search7_py311:$PS/report:$D/search11/report:$D/event_route7"
for a in "$@"; do
  if [[ "$a" = --physical=* ]]; then
    case "$a" in
      --physical=0) export CUDA_VISIBLE_DEVICES=2 ;;
      --physical=1) export CUDA_VISIBLE_DEVICES=3 ;;
      *) echo 'invalid physical card' >&2; exit 2 ;;
    esac
  fi
done
P=/disk/dengjiehui/conda/envs/TimeCAP38/bin/python
exec "$P" -u "$@"
