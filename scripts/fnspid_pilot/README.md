# FNSPID Pilot Pipeline

Builds a small, auditable pilot dataset for the LLM evidence-compression idea.

## Data Sources

- FNSPID GitHub: <https://github.com/Zdong104/FNSPID_Financial_News_Dataset>
- FNSPID Hugging Face: <https://huggingface.co/datasets/Zihan1004/FNSPID>
- Raw files used:
  - `Stock_price/full_history.zip`
  - `Stock_news/All_external.csv`

## Quick Start

From the repository root:

```powershell
python scripts/fnspid_pilot/run_pipeline.py
```

This downloads about 6.3GB of raw data, filters the pilot tickers, builds JSONL
datasets, and runs two light sanity baselines.

If the raw files are already present:

```powershell
python scripts/fnspid_pilot/run_pipeline.py --skip-download
```

For a fast debug pass over only the first 100k news rows:

```powershell
python scripts/fnspid_pilot/run_pipeline.py --skip-download --news-max-rows 100000
```

## Outputs

- `data/raw/fnspid/data_manifest.md`
- `data/interim/fnspid_pilot/prices_clean.csv`
- `data/interim/fnspid_pilot/news_clean.csv`
- `data/processed/fnspid_pilot/fnspid_pilot_rawtext.jsonl`
- `data/processed/fnspid_pilot/fnspid_pilot_retrieved.jsonl`
- `data/processed/fnspid_pilot/fnspid_pilot_structured_stub.jsonl`
- `data/processed/fnspid_pilot/label_audit.json`
- `data/processed/fnspid_pilot/dataset_audit.json`
- `data/processed/fnspid_pilot/audit_samples.csv`
- `outputs/fnspid_pilot/baselines/baseline_results.csv`

## Notes

- The pipeline uses only Python standard library plus `numpy`.
- News parsing is streaming and does not load the 5GB CSV into memory.
- Date-only news is retained with `leakage_flag=date_only_uncertain`.
- The first version does not call an LLM. It creates a structured-capsule stub
  so the next step can fill `evidence_capsules`.

