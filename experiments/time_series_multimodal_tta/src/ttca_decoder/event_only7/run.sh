#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# ustc physical 0/1/2/3 -> logical 2/3/0/1. Permit a single 3090 only.
physical=${2:-1}
case "$physical" in
    0) export CUDA_VISIBLE_DEVICES=2 ;;
    1) export CUDA_VISIBLE_DEVICES=3 ;;
    *) printf 'Only RTX 3090 physical 0 or 1 is allowed.\n' >&2;exit 2 ;;
esac
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=2026
cache=/disk/dengjiehui/.cache/timecap-research
export PYTHONPATH="$cache/timecap_q354_lib:$cache/timecap_search7_py311"
py=/disk/dengjiehui/conda/envs/TimeCAP38/bin/python
case "${1:-check}" in
    test) exec "$py" -m unittest -v test_study ;;
    check|probe|run|audit) exec "$py" -u study.py "${1:-check}" --physical "$physical" ;;
    *) printf 'Usage: bash run.sh {test|check|probe|run|audit} [physical_gpu]\n' >&2;exit 2 ;;
esac
