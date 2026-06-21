# TimeCAP Table 2 Baselines

This directory is where the Table 2 baseline work will live inside the main TimeCAP repo.

## What I confirmed first

- The TimeCAP paper and supplementary describe these baseline families as methods adapted from regression-style forecasting to discrete event prediction.
- `GPT4TS` has a public classification implementation in the official `One Fits All` repository.
- `Time-LLM` has a public repository, but its core `TimeLLM.py` only implements forecasting directly; a classification head still needs to be adapted for TimeCAP.
- `LLMTime` is an official zero-shot numeric forecasting codebase, so using it on TimeCAP requires an event-classification adaptation.
- For `PromptCast`, the paper/dataset are public, but I have not yet found a clean public training implementation that can be dropped in as-is for TimeCAP.

## External references already pulled into this repo

These were cloned under `/disk/dengjiehui/Projects/TimeCAP/external` so the work stays in the correct project:

- `Time-Series-Library`
- `NeurIPS2023-One-Fits-All`
- `Time-LLM`
- `llmtime`

For `PromptCast`, I have not yet pinned down a usable public implementation repo that can be cloned and run directly in this workspace.

## Public loader added here

- `common.py`: loads the released TimeCAP datasets with the exact split logic used by the encoder code, computes metrics, and builds dataset-specific prompts for the LLM baselines.
- `train_utils.py`: shared training and evaluation loop for trainable baselines.
- `gpt4ts_model.py`: local TimeCAP adapter of the official GPT4TS classification model.
- `time_llm_adapted.py`: local discrete-label adaptation of the official Time-LLM forecasting model.
- `run_gpt4ts_baseline.py`: training entry for GPT4TS on TimeCAP.
- `run_time_llm_baseline.py`: training entry for Time-LLM on TimeCAP.
- `run_timexl_baseline.py`: TimeXL wrapper that reuses TimeCAP splits/summaries, imports the encoder model from `/disk/dengjiehui/Projects/TimeXL`, and writes standard baseline artifacts.
- `run_prompt_baseline.py`: GPT-4 style prompt runner for `LLMTime` and `PromptCast` adaptations.

## Important scope note

`LLMTime`, `PromptCast`, and `Time-LLM` cannot be claimed as one-to-one plug-and-play reproductions on the released TimeCAP benchmark without adaptation, because the public TimeCAP release is an event-classification benchmark, while these methods were originally released for numeric forecasting. The goal here is to reproduce the paper's baseline direction as faithfully as the public artifacts allow, and to mark every adaptation explicitly.

`TimeXL` is also wrapped as an adaptation here: the public code lives in a separate repository and expects its own text-embedding / encoder pipeline, so the TimeCAP baseline entry keeps the official architecture and loss, but plugs it into the released TimeCAP splits and local summary files.

## Current validation status

- `LLMTime` dry-run prompt generation was verified successfully with:
  `python -m baselines.run_prompt_baseline --method llmtime --dataset finance_sp500 --dry-run --limit 2 --results-dir /tmp/timecap_baseline_results`
- `Time-LLM` discrete-label adaptation was smoke-tested successfully on a tiny `weather_hs` subset with local `encoder/bert-base-cased`.
- `GPT4TS` was smoke-tested successfully on a tiny `weather_hs` subset using local `/disk/dengjiehui/Projects/TimeCAP/gpt2_model`.
- `TimeXL` was smoke-tested successfully on a tiny `weather_hs` subset with:
  `python -m baselines.run_timexl_baseline --dataset weather_hs --epochs 1 --batch-size 2 --embedding-batch-size 2 --max-train-samples 4 --max-eval-samples 4 --results-dir /tmp/timecap_timexl_smoke`

## Example commands

Dry-run an LLMTime-style prompt build:

```bash
cd /disk/dengjiehui/Projects/TimeCAP
conda run --no-capture-output -n TimeCAP38 python -m baselines.run_prompt_baseline \
  --method llmtime \
  --dataset finance_sp500 \
  --dry-run \
  --limit 2
```

Train the Time-LLM adaptation on a small subset:

```bash
cd /disk/dengjiehui/Projects/TimeCAP
conda run --no-capture-output -n TimeCAP38 python -m baselines.run_time_llm_baseline \
  --dataset weather_hs \
  --llm-model BERT \
  --llm-source encoder/bert-base-cased \
  --epochs 1 \
  --batch-size 2 \
  --max-train-samples 4 \
  --max-eval-samples 4
```

Train GPT4TS once a local `gpt2` directory is available:

```bash
cd /disk/dengjiehui/Projects/TimeCAP
conda run --no-capture-output -n TimeCAP38 python -m baselines.run_gpt4ts_baseline \
  --dataset weather_hs
```

Run the GPT2-based Time-LLM adaptation with the same local backbone:

```bash
cd /disk/dengjiehui/Projects/TimeCAP
conda run --no-capture-output -n TimeCAP38 python -m baselines.run_time_llm_baseline \
  --dataset weather_hs \
  --llm-model GPT2
```

Train the TimeXL wrapper on a small subset with the local BERT encoder:

```bash
cd /disk/dengjiehui/Projects/TimeCAP
conda run --no-capture-output -n TimeCAP38 python -m baselines.run_timexl_baseline \
  --dataset weather_hs \
  --epochs 1 \
  --batch-size 2 \
  --embedding-batch-size 2 \
  --max-train-samples 4 \
  --max-eval-samples 4
```

Run the full trainable sweep, including TimeXL:

```bash
cd /disk/dengjiehui/Projects/TimeCAP
bash baselines/run_full_trainable_sweep.sh
```

If you want TimeXL to use a different text encoder, set `TIMEXL_LM_MODEL` and optionally `TIMEXL_TOKENIZER` before running the sweep.
