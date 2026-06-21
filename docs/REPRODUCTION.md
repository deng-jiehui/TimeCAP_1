# TimeCAP Reproduction

## Environment

This repository was reproduced in the `TimeCAP38` conda environment.

## Offline Reproduction

The released prediction files in `dataset/*/gpt_predict_*` can be re-evaluated offline with:

```bash
cd /disk/dengjiehui/Projects/TimeCAP
conda run --no-capture-output -n TimeCAP38 python evaluate_released_predictions.py
```

This computes `accuracy`, `f1_micro`, and `f1_macro` for:

- `gpt_predict_time`
- `gpt_predict_text`
- `gpt_predict_in-context`

across:

- `weather_hs`
- `weather_ny`
- `weather_sf`
- `finance_nikkei`
- `finance_sp500`
- `healthcare_mortality`
- `healthcare_positive`

To save consolidated CSVs and figures for both the released prediction files and the encoder runs:

```bash
cd /disk/dengjiehui/Projects/TimeCAP
conda run --no-capture-output -n TimeCAP38 python generate_reproduction_artifacts.py --output-dir /disk/dengjiehui/Projects/TimeCAP/artifacts/reproduction
```

This writes:

- `artifacts/reproduction/released_prediction_metrics.csv`
- `artifacts/reproduction/encoder_metrics.csv`
- `artifacts/reproduction/encoder_all_metrics.csv`
- `artifacts/reproduction/combined_metrics.csv`
- `artifacts/reproduction/REPORT.md`
- `artifacts/reproduction/figures/*.png`
- `artifacts/reproduction/figures/confusion_matrices/*.png`

`REPORT.md` also records which saved artifact is closest to which paper item. In particular,
the saved metric CSVs and comparison bar charts are the closest derived artifacts to paper
Table 2, while the confusion matrices are custom diagnostic figures with no direct paper
figure counterpart.

To recover TEST-split encoder metrics and AUROC from already-saved encoder predictions without
retraining, run:

```bash
cd /disk/dengjiehui/Projects/TimeCAP
conda run --no-capture-output -n TimeCAP38 python postprocess_encoder_results.py
```

This writes `test_*` and `all_*` metric/prediction files into each directory under
`encoder/results/*`, allowing `generate_reproduction_artifacts.py` to prefer TEST-split encoder
metrics for paper-facing summaries while still keeping ALL-split diagnostics.

## Local Fixes Applied

- `encoder/data_provider/data_loader.py`
  - fixed the healthcare dataset path from `dataset/illness` to `dataset/healthcare`
  - switched tokenizer imports to lazy loading
  - aligned finance label names with the released label semantics
- `encoder/model.py`
  - switched language-model imports to lazy loading
  - added a local Hugging Face cache path under `encoder/.hf_cache`
  - prefers the local checkpoint directory `encoder/bert-base-cased` when available
- `encoder/run.sh`
  - fixed duplicated weather `model_id` values so all three weather datasets run correctly
- `encoder/exp.py`
  - future runs now save both TEST-split and ALL-split metrics/predictions
  - future runs now save AUROC alongside accuracy, F1-micro, and F1-macro
- `postprocess_encoder_results.py`
  - derives TEST-split encoder metrics from already-saved ALL predictions when retraining is not necessary

## Full Encoder Training

The original encoder training entrypoint is:

```bash
cd /disk/dengjiehui/Projects/TimeCAP/encoder
conda run --no-capture-output -n TimeCAP38 python run.py --root_path finance_sp500 --model_id finance_sp500 --data finance --n_heads 4
```

Full encoder reproduction has been completed on this machine using the local checkpoint directory
`encoder/bert-base-cased`.

The full run log is saved at:

- `encoder/logs/full_run_gpu3_20260408_121354.log`

The encoder output directories are under:

- `encoder/results`
