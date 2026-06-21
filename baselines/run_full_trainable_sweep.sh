#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/disk/dengjiehui/Projects/TimeCAP"
RESULTS_DIR="${REPO_ROOT}/artifacts/baselines/trainable"
SEEDS=("2026")
DATASETS=(
  "weather_hs"
  "weather_ny"
  "weather_sf"
  "finance_sp500"
  "finance_nikkei"
  "healthcare_positive"
  "healthcare_mortality"
)

export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/tmp/pycache_timecap}"

cd "${REPO_ROOT}"

for seed in "${SEEDS[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    gpt4ts_metrics="${RESULTS_DIR}/gpt4ts/${dataset}/seed${seed}/metrics.json"
    if [[ ! -f "${gpt4ts_metrics}" ]]; then
      CUDA_VISIBLE_DEVICES=1 conda run --no-capture-output -n TimeCAP38 python -m baselines.run_gpt4ts_baseline \
        --dataset "${dataset}" \
        --seed "${seed}" \
        --results-dir "${RESULTS_DIR}"
    fi

    time_llm_metrics="${RESULTS_DIR}/time-llm/${dataset}/seed${seed}/metrics.json"
    if [[ ! -f "${time_llm_metrics}" ]]; then
      CUDA_VISIBLE_DEVICES=2 conda run --no-capture-output -n TimeCAP38 python -m baselines.run_time_llm_baseline \
        --dataset "${dataset}" \
        --llm-model GPT2 \
        --batch-size 1 \
        --seed "${seed}" \
        --results-dir "${RESULTS_DIR}"
    fi

    timexl_metrics="${RESULTS_DIR}/timexl/${dataset}/seed${seed}/metrics.json"
    if [[ ! -f "${timexl_metrics}" ]]; then
      timexl_cmd=(
        conda run --no-capture-output -n TimeCAP38 python -m baselines.run_timexl_baseline
        --dataset "${dataset}"
        --seed "${seed}"
        --results-dir "${RESULTS_DIR}"
      )
      if [[ -n "${TIMEXL_LM_MODEL:-}" ]]; then
        timexl_cmd+=(--lm-model "${TIMEXL_LM_MODEL}")
      fi
      if [[ -n "${TIMEXL_TOKENIZER:-}" ]]; then
        timexl_cmd+=(--tokenizer "${TIMEXL_TOKENIZER}")
      fi
      if [[ -n "${TIMEXL_ROOT:-}" ]]; then
        timexl_cmd+=(--timexl-root "${TIMEXL_ROOT}")
      fi
      CUDA_VISIBLE_DEVICES="${TIMEXL_CUDA_VISIBLE_DEVICES:-1}" "${timexl_cmd[@]}"
    fi
  done
done

conda run --no-capture-output -n TimeCAP38 python -m baselines.summarize_results \
  --results-dir "${RESULTS_DIR}" \
  --output "${RESULTS_DIR}/summary_seeded.csv"
