# Time-Series Multimodal TTA Experiment

This experiment keeps TimeCAP's encoder + retrieval + in-context idea as the
base architecture, then extends it toward structured evidence, retrieval/cache
adaptation, and test-time adaptation for multimodal time series.

## Current Handoff Summary

This directory is the active workspace for the TimeCAP innovation experiments.
Everything experimental should stay under
`experiments/time_series_multimodal_tta/`; do not modify the original TimeCAP
source when testing new ideas.

The current research split is:

- **Strict TimeCAP reproduction baseline**: original released TimeCAP datasets
  and `gpt_summary` text. This is the baseline and should not be structurally
  changed.
- **TimeCAP-faithful LLM-side TTA diagnostic**: reconstructs the released
  summary retrieval in-context prompt with our API, then tests retrieval
  calibration and adaptive contrastive prompt construction. This line is
  documented in `TIMECAP_FAITHFUL_LLM_TTA_ARCHITECTURE.md` and should be treated
  as a baseline/diagnostic rather than the final proposed method.
- **Weather NY method sandbox**: tests structured evidence embedding,
  PhaseFormer-style tokenization, frequency token, gate fusion, and TTT against
  known Weather NY reproduction records.
- **FNSPID pilot**: adapts the TimeCAP skeleton to financial news and price
  windows. This is not a strict original-TimeCAP reproduction; it is an
  adapted dataset line for testing whether LLM-produced structured evidence is
  useful.

Current status:

- The active paper-facing innovation line is now **TTCA
  (Test-Time Collaboration Adaptation)**: the encoder expert and released
  in-context LLM expert stay frozen, and the test-time adaptation target is the
  collaboration policy between them.
- The current main TTCA protocol candidate is **source-calibrated streaming
  sparse call + task-type reliability adoption**. A source-domain uncertainty
  threshold decides whether to call the LLM sample-by-sample on target; only
  called conflict samples are eligible for adoption, and the adoption rule uses
  the task-type source precision threshold (`binary=0.50`, `multi=0.55`).
- The TTCA main protocol follows a strict no-peeking rule: for target sample
  `t`, call/adoption/guard decisions may use only source/validation information,
  the current sample's unlabeled signals, and unlabeled memory from target
  samples `1..t-1`. Full target-test ranking, full target-test quantiles, and
  full-batch prediction-distribution guards such as the current JS cap are
  replay diagnostics only, not deployable main results.
- The older offline TDA/cache + LLM fusion line, including
  `minority_boost_agreement_gate`, is retained as a baseline/historical
  diagnostic. It should not be described as the current TTCA proposed method,
  and its TDA cache/logits must not be used inside TTCA.
- TimeCAP-faithful retrieval-calibrated in-context prompting, LODO routers,
  oracle routers, adaptive TDA variants, and reliability-weighted mixtures are
  diagnostic or upper-bound probes unless a document explicitly marks them as a
  fixed deployable protocol.
- Oracle grid files such as `offline_oracle_joint_tda_incontext.json` and TTCA
  oracle-router outputs are upper bounds only. They must not be mixed into the
  fixed-method result table.

Use CUDA only. The scripts intentionally refuse CPU fallback for the main
experiment runs.

## Core Idea

Original TimeCAP has two stages:

1. Train a multimodal encoder and export sample embeddings.
2. Use those embeddings to retrieve top-k training examples, then run the
   `gpt_predict_in-context` prompt with reference summaries and outcomes.

The historical unified offline TDA/LLM protocol kept that skeleton but moved a
baseline fusion step to test time:

1. Train or load a fixed TimeCAP-style encoder and export base logits plus
   sample embeddings.
2. Build a historical cache from the allowed train/tune side of the split.
3. Use validation/tune data only to select the non-LLM TDA/cache configuration.
4. On the test split only, compute TDA cache logits without updating model
   weights.
5. Optionally parse offline LLM in-context predictions into hard or soft label
   distributions for the test split only.
6. Fuse the base/TDA logits with the test-time LLM distribution through a fixed
   reliability rule such as `minority_boost_agreement_gate`.
7. Report fixed methods, diagnostic methods, and oracle grids in separate
   tables.

The current TTCA main protocol is separate from the TDA/cache fusion line:

1. Freeze the static-base encoder expert and released in-context LLM expert.
2. Calibrate an encoder-uncertainty call threshold from source-domain data.
3. Apply that threshold sequentially to the target stream to decide whether the
   LLM would be called.
4. On called samples only, compare encoder and LLM predictions; agreement
   samples abstain from switching.
5. Adopt the LLM on conflict samples only when the source reliability field
   passes the fixed task-type threshold.
6. Report nominal call budget, realized target call rate, switch rate,
   correct/harmful switches, macro-F1, accuracy, AUROC where available, and
   deployability/audit flags.

Under the strict no-peeking protocol, target test labels are used only for final
evaluation or explicitly marked oracle upper bounds. Unlabeled target samples
are also not available as a full batch to the main method: any method that sorts
the whole target split, computes target-wide quantiles, or caps drift against
the final target-test prediction distribution must be reported separately as a
batch replay diagnostic.

## Strict TTCA Protocol Reset

The paper-facing TTCA line now uses a strict original-test-preserved reset:

1. Keep the original dataset records unchanged.
2. Preserve the original `test` split as `final_test`; it is not used for
   calibration, hyperparameter selection, or call-gate tuning.
3. Re-split only the original `train/val` pool into `train/calib/dev = 60/20/20`.
4. Tune only on `calib/dev`, then write `locked_hparams.json`.
5. Run final evaluation once with the locked hparams and final-test LLM
   predictions.

Entry points:

```bash
/disk/dengjiehui/conda/envs/TimeCAP38/bin/python \
  experiments/time_series_multimodal_tta/src/fnspid/build_strict_chrono_protocol.py \
  --run_name strict_original_test_preserved_v1

/disk/dengjiehui/conda/envs/TimeCAP38/bin/python \
  experiments/time_series_multimodal_tta/src/fnspid/run_ttca_strict_dev_tune.py \
  --strict_manifest <strict_split_manifest.json> \
  --calib_llm_predictions <calib-jsonl-or-csv> \
  --dev_llm_predictions <dev-jsonl-or-csv>

/disk/dengjiehui/conda/envs/TimeCAP38/bin/python \
  experiments/time_series_multimodal_tta/src/fnspid/run_ttca_locked_final.py \
  --strict_manifest <strict_split_manifest.json> \
  --locked_hparams <locked_hparams.json> \
  --final_llm_predictions <final-test-jsonl-or-csv>
```

The manifest audit writes `strict_split_audit.md` and must show zero overlap
between `train`, `calib`, `dev`, and `final_test`. Optional future-holdout
imports are supported as a separate extension, but they are not required for
this main protocol and must not replace the preserved original test split
without creating a new protocol version.

## Added Files

All experiment code lives under `experiments/time_series_multimodal_tta/`.
The original TimeCAP code is imported as a read-only dependency and is not
modified by this experiment.

- `src/generate_evidence_tokens.py`: deterministic smoke-test compressor that
  writes auditable evidence states and compact text tokens.
- `src/structured_evidence_dataset.py`: TimeCAP dataset wrapper that pairs each
  time-series window with a structured evidence JSON state.
- `src/structured_evidence_encoder.py`: field-level embedding and set encoder
  for structured evidence states.
- `src/phase_patch_embedding.py`: PhaseFormer-style phase tokenization used as
  an experiment-local replacement for TimeCAP patch embedding.
- `src/model_structured_evidence.py`: TimeCAP patch encoder variant that appends
  one structured evidence token before the Transformer encoder.
- `src/model_retrieval_evidence.py`: trainable TimeCAP-style retrieval memory
  adapter that injects top-k label-conditioned in-context evidence.
- `src/run_incontext_evidence.py`: original TimeCAP-style in-context prompt
  runner with structured evidence states and selectable retrieval embeddings.
- `src/generate_evidence_states_llm.py`: OpenAI-compatible API entry point for
  generating structured evidence states with an external LLM.
- `src/smoke_structured_evidence.py`: forward-pass smoke test.
- `src/train_structured_evidence.py`: train/evaluate the structured evidence
  embedding variant and cite an existing TimeCAP baseline summary.
- `references/phaseformer_openreview_Lk9SqMQzhX.pdf`: local copy of the
  PhaseFormer paper used by this experiment line.
- `src/fnspid/build_subset.py`: build the small FNSPID pilot subset from local
  price and news files.
- `src/fnspid/generate_llm_evidence.py`: generate or reuse cached LLM
  structured evidence for FNSPID.
- `src/fnspid/llm_modules.py`: modular LLM prompt/parse helpers for title
  top-k selection, event evidence extraction, and ReAct context formatting.
- `src/fnspid/react_news_tools.py`: deterministic web search, URL fetch, and
  article-text extraction tools with experiment-local disk cache.
- `src/fnspid/generate_react_evidence.py`: ReAct-style FNSPID evidence
  pipeline that composes title selection, web tools, event extraction, and
  optional reflection.
- `src/fnspid/materialize_timecap_news_text.py`: materialize selected news
  summaries directly into `news_texts[].text` so the strict TimeCAP text encoder
  can read them without changing the baseline runner.
- `src/fnspid/materialize_timecap_sample_summary.py`: generate TimeCAP
  `gpt_summary`-style sample summaries from each FNSPID 20-market-day price
  window and write them to `timecap_summary`.
- `src/fnspid/build_qwen_text_embeddings.py`: build local Qwen3 event-text
  embedding banks from materialized FNSPID event timelines and linked article
  text.
- `src/fnspid/reflect_llm_evidence.py`: reflection pass that makes the FNSPID
  evidence state more conservative.
- `src/fnspid/train_structured_only.py`: train the FNSPID non-API
  structured-evidence model.
- `src/fnspid/ttt_structured_only.py`: main offline TDA/TTA evaluation entry
  point. It evaluates historical-cache adaptation, offline LLM in-context
  fusion, fixed gates, diagnostic reliability routes, and oracle grids.
- `src/fnspid/summarize_offline_gate_ablation.py`: summarizes fixed offline
  gate ablations separately from diagnostic probes and oracle upper bounds.
- `src/fnspid/run_offline_gate_ablation.py`: runs the canonical fixed offline
  gate ablations, skipping already materialized outputs by default.
- `src/fnspid/run_strict_timecap_baseline.py`: FNSPID TimeCAP-style adaptation
  that reuses the original TimeCAP multimodal encoder architecture, exports
  embeddings, retrieves train examples only, and runs a plain in-context prompt
  without structured evidence.
- `src/fnspid/run_timecap_incontext.py`: FNSPID-adapted TimeCAP-style
  encoder embedding -> retrieval -> LLM in-context runner.
- `src/run_timecap_faithful_incontext.py`: released TimeCAP dataset runner that
  reconstructs the `gpt_summary + encoder embedding retrieval + in-context`
  prompt flow with an OpenAI-compatible API and LLM-side retrieval-calibration
  TTA variants.
- `TIMECAP_FAITHFUL_LLM_TTA_ARCHITECTURE.md`: architecture and result note for
  the current TimeCAP-faithful LLM-side TTA diagnostic. It records why the line
  is useful but not yet story-strong enough to be the main innovation.
- `CONFLICT_AWARE_LLM_TTA_PILOT.md`: first conflict-aware LLM TTA pilot. It
  records that naive reflection/source-verification/majority-vote on
  encoder-LLM conflict samples can hurt when the initial in-context LLM is
  already more reliable than the encoder.

## Reproducibility Boundary

For paper writing, keep these terms separate:

- **Original / strict TimeCAP baseline** means the original TimeCAP route and
  its reproduction records. Do not include our FNSPID adapted scripts under
  this name.
- **TimeCAP-style adapted run** means the same high-level skeleton is kept, but
  dataset handling, prompts, labels, and/or encoder checkpoints are adapted.
- **FNSPID title-only adaptation** means `fnspid_strict_v2_raw.jsonl`, where
  `Article` and released summary columns are empty and `news_texts[].text` is
  only the title fallback. This is not a paper-faithful TimeCAP text baseline.
- **FNSPID summary-materialized adaptation** means selected pre-prediction news
  is summarized into `news_texts[].text`, which is closer to TimeCAP's
  `gpt_summary` input condition.
- **Proposed structured evidence method** means LLM output is used as an
  auditable evidence state, then embedded or inserted into the TimeCAP-style
  pipeline.
- **Fixed offline TTA method** means one predeclared configuration evaluated
  across all datasets without selecting hyperparameters on the eval labels.
- **Diagnostic method** means a no-training probe or a tune-calibrated probe
  used to understand failure modes. It is useful for analysis but excluded from
  the default main table.
- **Oracle grid** means a test-side upper bound over multiple configurations.
  It can reveal whether a signal exists, but it is not a deployable fixed method
  and must be reported separately.

This matters because reviewers will expect controlled comparisons. When
claiming improvement over TimeCAP, use the strict Weather NY baseline or a
fresh strict baseline run. When discussing FNSPID, describe it as an adapted
financial-news pilot unless a full strict reproduction protocol is added.

The current git worktree has modifications outside `experiments/` from earlier
reproduction work. Treat them as separate from this method unless explicitly
audited.

## Unified Offline TTA Protocol

The current paper-facing experiment should use this single protocol unless a
section explicitly says it is historical or diagnostic:

1. Run the base TimeCAP-style encoder once per dataset and keep its logits and
   embeddings fixed.
2. Build a historical cache from non-eval data only.
3. Evaluate fixed TDA/cache updates with the same cache configuration across all
   datasets.
4. Inject offline LLM in-context labels only as test-time in-context TTA. The
   main protocol never reads tune/validation LLM predictions and never uses
   tune/validation LLM predictions to select fusion parameters.
5. Use `minority_boost_agreement_gate` as the stable fixed fusion rule for
   Weather/Healthcare, and the fixed `agreement_or_low_confidence` guard for
   Finance test-time in-context TTA.
6. Put reliability routers, adaptive cache variants, tune-calibrated gates, and
   test-selected oracle grids in separate diagnostic or oracle tables.

Use `--offline_llm_protocol test_time` for main runs. The older
`--offline_llm_protocol tune_calibrated_diagnostic` mode is retained only for
diagnostics; its outputs are written with `protocol_scope=diagnostic`.

Canonical commands:

```bash
/disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_unified_tta_ttt.py \
  --action run \
  --rerun_invalid \
  --stop_on_error

/disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_unified_tta_ttt.py \
  --action audit \
  --strict \
  --show_warnings

/disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/summarize_offline_tda_incontext.py \
  --metric f1_macro

/disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/summarize_offline_gate_ablation.py \
  --metric f1_macro \
  --show_method_stats \
  --show_warnings

/disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/summarize_offline_gate_ablation.py \
  --metric f1_macro \
  --include_diagnostic \
  --include_oracle \
  --show_method_stats \
  --show_warnings
```

`run_unified_tta_ttt.py` is the paper-facing orchestration layer. It keeps the
method stages consistent across datasets: Weather/Healthcare run fixed encoder
outputs through historical TDA/cache plus test-time in-context TTA, while Finance
uses the deterministic event-context head plus the same test-only in-context TTA
boundary. Each main output should include `unified_tta_ttt_protocol` with
`llm_training_usage=none`, `validation_llm_usage=none`, and
`incontext_split=test`.

Latest unified main table after the 2026-06-02 rerun:

| Dataset | Stage | Base F1 | Main F1 | Delta |
| --- | --- | ---: | ---: | ---: |
| `weather_ny` | TDA/cache + test-time in-context TTA | 0.6298 | 0.6641 | +0.0343 |
| `weather_sf` | TDA/cache + test-time in-context TTA | 0.5644 | 0.6727 | +0.1083 |
| `weather_hs` | TDA/cache + test-time in-context TTA | 0.6367 | 0.6201 | -0.0166 |
| `healthcare_mortality` | TDA/cache + test-time in-context TTA | 0.7475 | 0.8419 | +0.0944 |
| `healthcare_positive` | TDA/cache + test-time in-context TTA | 0.8902 | 0.9485 | +0.0583 |
| `finance_sp500` | event-context head + guarded test-time in-context TTA | 0.4139 | 0.4151 | +0.0012 |
| `finance_nikkei` | event-context head + guarded test-time in-context TTA | 0.5046 | 0.5076 | +0.0029 |

Mean F1 delta is `+0.0404`, with positive movement on `6/7` datasets. Finance
uses fixed guard settings, not validation-selected LLM fusion: `weight=0.05`,
`label_confidence=0.5`, `guard_mode=agreement_or_low_confidence`, and
`base_confidence_threshold=0.35`. Raw finance in-context coverage is `1.0`; the
guard accepts `169/247` SP500 samples and `133/247` Nikkei samples.

Oracle and diagnostic results remain separate. For example, the historical
`weather_sf` F1 `0.7053` result comes from
`offline_oracle_joint_tda_incontext.json` and should be described only as an
upper bound, not as the fixed main method.

### Weather/Healthcare Prompt Boundary

For Weather and Healthcare, keep the original TimeCAP prompt wording as the
mainline protocol. The offline LLM predictions and in-context labels for these
datasets should continue to come from the released/original prompt family
(`gpt_summary`, `gpt_predict_*`, and TimeCAP-style in-context prompts), so the
main result remains comparable to the strict TimeCAP setting.

The finance controlled-JSON prompt is not a replacement prompt for Weather or
Healthcare. The transferable part is only the output-control idea: if we later
add Weather or Healthcare controlled JSON, it must use a domain-specific schema
and closed vocabulary, and it must be reported as a separate ablation or
diagnostic variant. Do not mix controlled-JSON variants into the original-prompt
main table.

## Environment And API

Run from the repo root:

```bash
cd /disk/dengjiehui/Projects/TimeCAP
```

Use the project environment:

```bash
conda run -n TimeCAP38 python --version
```

LLM scripts read `.env` from the current directory, the repo root, or
`experiments/time_series_multimodal_tta/.env`. The active variables are:

```bash
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_API_KEY=your_key
OPENAI_MODEL=deepseek-v4-flash
```

For DeepSeek, keep `--thinking_type disabled`; the LLM client passes this as an
extra chat-completions payload. Cache outputs are written under
`experiments/time_series_multimodal_tta/cache/`.

## Local Text Embeddings

The Qwen3 embedding model is kept under the experiment-local disk path:

```bash
/disk/dengjiehui/Projects/TimeCAP/experiments/time_series_multimodal_tta/models/Qwen3-Embedding-0.6B
```

Qwen3 loading requires a `transformers` version that knows `model_type=qwen3`;
this machine's `TimeCAP38` environment was tested with
`transformers==4.51.3` and `sentence-transformers==5.5.1`.

Build event-text embeddings from the materialized FNSPID timeline JSONL:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/build_qwen_text_embeddings.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_react_cleanbody_deterministic_prevday_notools_compact_article_events.jsonl \
  --model_dir experiments/time_series_multimodal_tta/models/Qwen3-Embedding-0.6B \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_qwen3_event_text_embeddings.npz \
  --device cuda
```

Use that bank in the event-timeline model:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_structured_only.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_react_cleanbody_deterministic_prevday_notools_compact_article_events.jsonl \
  --evidence_mode none \
  --event_mode timeline \
  --event_text_embedding_path experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_qwen3_event_text_embeddings.npz \
  --device cuda
```

## Smoke Run

From the repo root:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/smoke_structured_evidence.py \
  --dataset weather_ny \
  --fusion_mode append \
  --device cuda
```

The smoke script checks that Weather NY time windows and structured evidence
states produce classifier logits with shape `[batch, 2]`.

PhaseFormer-style encoder smoke test:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/smoke_structured_evidence.py \
  --dataset weather_ny \
  --patch_encoder phase \
  --phase_period 6 \
  --evidence_mode structured \
  --fusion_mode append \
  --freq_mode none \
  --device cuda
```

## Training

Use the existing TimeCAP baseline records directly; do not rerun the original
baseline unless needed.

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/train_structured_evidence.py \
  --dataset weather_ny \
  --epochs 40 \
  --batch_size 256 \
  --learning_rate 3e-4 \
  --fusion_mode append \
  --freq_mode none \
  --device cuda
```

Frequency-token add-on:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/train_structured_evidence.py \
  --dataset weather_ny \
  --epochs 40 \
  --batch_size 256 \
  --learning_rate 3e-4 \
  --fusion_mode append \
  --freq_mode token \
  --device cuda
```

For a quick training smoke test:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/train_structured_evidence.py \
  --dataset weather_ny \
  --epochs 1 \
  --batch_size 32 \
  --max_train_batches 2 \
  --max_eval_batches 2 \
  --fusion_mode gate_append \
  --freq_mode none \
  --device cuda
```

Outputs are saved under `experiments/time_series_multimodal_tta/runs_weather_encoder/`.

PhaseFormer-style patch replacement:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/train_structured_evidence.py \
  --dataset weather_ny \
  --epochs 40 \
  --batch_size 256 \
  --learning_rate 3e-4 \
  --patch_encoder phase \
  --phase_period 6 \
  --evidence_mode none \
  --fusion_mode append \
  --freq_mode none \
  --device cuda
```

TimeCAP-style retrieval memory adapter:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/train_structured_evidence.py \
  --dataset weather_ny \
  --epochs 40 \
  --batch_size 256 \
  --learning_rate 3e-4 \
  --patch_encoder phase \
  --phase_period 6 \
  --evidence_mode structured \
  --fusion_mode append \
  --retrieval_mode memory \
  --retrieval_top_k 4 \
  --baseline_target in_context \
  --device cuda
```

## Current Weather NY Results

Use TimeCAP reproduction records as the comparison reference, not external-model
baselines. The local reproduction report is
`artifacts/reproduction/REPORT.md`.

| Method | Test Accuracy | Test F1 Macro | Test AUROC |
| --- | ---: | ---: | ---: |
| TimeCAP encoder reproduction | 0.6064 | 0.5387 | 0.6973 |
| TimeCP text reproduction | 0.6888 | 0.6251 | - |
| Time+Text in-context reproduction | 0.7207 | 0.6412 | - |
| Paper TimeCAP Table 2 | - | 0.6760 | - |
| Structured evidence append | 0.6250 | 0.5458 | 0.6653 |
| Structured evidence + frequency token | 0.7101 | 0.5941 | 0.7092 |
| Frequency token only | - | 0.6202 | - |
| Frequency token only + gate append | - | 0.6223 | - |
| Structured evidence + frequency token + gate append | - | 0.6064 | - |
| PhaseFormer-style tokenization only | 0.7314 | 0.6178 | 0.6961 |
| PhaseFormer-style tokenization + structured evidence | 0.7660 | 0.6372 | 0.6956 |
| PhaseFormer-style tokenization + structured evidence + gate append | 0.7207 | 0.6236 | 0.7019 |

Current status: the PhaseFormer-style structured-evidence variant is close to
the released in-context baseline but still below it. The in-context proxy
memory adapter underperformed, so the main line now returns to the original
TimeCAP architecture: retrieval top-k examples are fed to the LLM prompt, and
the experiment varies the evidence representation and the retrieval encoder.
Transformer-internal frequency token is kept as a diagnostic ablation. For the
finance line, frequency-domain information is now treated as an explicit
modality and fused at the final prediction layer.

For a freq-only control, set `--evidence_mode none`.

## In-Context Evidence Prompt

Dry-run the original TimeCAP in-context path with released retrieval embeddings
and structured evidence prompts:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/run_incontext_evidence.py \
  --dataset weather_ny \
  --split test \
  --prompt_mode evidence \
  --retrieval_source released \
  --example_k 5 \
  --limit 3 \
  --dry_run \
  --device cuda
```

Use the current best structured-evidence encoder as the retrieval encoder:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/run_incontext_evidence.py \
  --dataset weather_ny \
  --split test \
  --prompt_mode evidence \
  --retrieval_source structured_checkpoint \
  --structured_checkpoint experiments/time_series_multimodal_tta/runs_weather_encoder/weather_ny_structured_heuristic_v1_pephase_evstructured_append_freqnone_pp6_seed2026_dm64_lr0.0003/best_model.pth \
  --example_k 5 \
  --limit 3 \
  --dry_run \
  --device cuda
```

Remove `--dry_run` to call the configured OpenAI-compatible API. Outputs are
written to `experiments/time_series_multimodal_tta/runs_weather_incontext/`.

### Pilot Results

API pilot settings:

- model from `.env`: OpenAI-compatible chat API
- `--max_tokens 512`
- `--thinking_type disabled`
- metrics exclude parse failures; current pilots had `parse_failed=0`

| Run | Prompt | Retrieval | n | Accuracy | F1 Macro |
| --- | --- | --- | ---: | ---: | ---: |
| API probe | evidence | released embeddings | 5 | 0.8000 | 0.4444 |
| pilot30 | evidence | released embeddings | 30 | 0.7000 | 0.4118 |
| pilot30 | summary + evidence | released embeddings | 30 | 0.7000 | 0.4118 |
| pilot30 | evidence | structured checkpoint | 30 | 0.8000 | 0.5673 |
| pilot100 | evidence | structured checkpoint | 100 | 0.7600 | 0.5536 |
| pilot100 | summary + evidence | structured checkpoint | 100 | 0.7600 | 0.5536 |

Observed issue in `pilot100`: true labels were `{not rain: 91, rain: 9}`,
predictions were `{not rain: 77, rain: 23}`. The structured checkpoint
retrieval improves over released retrieval in the evidence prompt, but the
prompt currently over-predicts rain, causing too many false positives.

## Next Upgrade

Run the original TimeCAP in-context prompt path with structured evidence:

1. released TimeCAP embeddings + structured evidence prompt
2. structured-evidence checkpoint embeddings + structured evidence prompt
3. compare the above against the released in-context baseline

This keeps the architecture faithful to TimeCAP while testing the two
innovation points separately: structured evidence compression and better
retrieval embeddings.

After that, the heuristic compressor can be replaced with an LLM compressor
that emits the same JSON schema under `artifacts/evidence_states`. The prompt
path does not need to change because it already consumes the distilled token
files.

The LLM compressor reads `.env` from the repo root, current working directory,
or `experiments/time_series_multimodal_tta/.env`:

```bash
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=your_key
OPENAI_MODEL=gpt-4.1-mini
```

Then run:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/generate_evidence_states_llm.py \
  --dataset weather_ny \
  --input_path /path/to/input.jsonl \
  --variant llm_v1
```

## FNSPID Pilot: Separated Lines

We now keep the FNSPID pilot split into two independent lines:

- `LLM-prompt diagnostic`: retrieved examples plus LLM prompt, using raw price
  context and retrieved news text. This calls an external API and is not the
  main architecture line.
- `SE-only`: trainable price encoder plus structured evidence fields, without
  any in-context LLM prompt.
- `Retrieval/in-context model`: future no-API architecture line. Retrieved
  training examples should be encoded inside the model as memory tokens or
  label-conditioned context states.

The current subset is anchored by news dates so that every sample has matched
same-day or lookback news:

- samples: 40
- tickers: `AAPL`, `A`
- split: train 28 / val 4 / test 8
- labels: down 13 / stable 15 / up 12
- retrieved news count: min 5 / mean 5 / max 5

The stricter v2 subset fixes the first round of data-adaptation problems:

- samples: 516
- tickers: `AAPL`, `AMZN`, `GOOG`, `GOOGL`, `JPM`, `LLY`, `NVDA`, `TSLA`,
  `XOM`; single-character ticker `A` is removed
- split: train 362 / val 51 / test 103
- labels: down 189 / stable 78 / up 249
- news cutoff: previous day only; same-day news count `0`
- news text: empty text count `0`; all 2520 news texts use
  `text_source=title_fallback` because target rows in `All_external.csv` have
  empty `Article` and summary fields
- cache location: `experiments/time_series_multimodal_tta/cache/fnspid_news_filter/strict_v2_news.csv`

Main FNSPID files:

```bash
experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_raw.jsonl
experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_audit.json
experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_incontext.jsonl
experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_structured.jsonl
experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_llm_structured.jsonl
experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_llm_structured_reflect.jsonl
experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_raw.jsonl
experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_audit.json
experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_incontext.jsonl
experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_structured.jsonl
experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_react_events.jsonl
experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_timecap_price_summary.jsonl
experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_timecap_news_summary.jsonl
experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_raw.jsonl
experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_audit.json
experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_incontext.jsonl
experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_structured.jsonl
experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_timecap_price_summary.jsonl
```

Raw source files expected by the subset builder:

```bash
experiments/data/raw/fnspid/full_history.zip
experiments/data/raw/fnspid/All_external.csv
```

Current pilot results:

| Line | Run | n | Accuracy | F1 Macro | Note |
| --- | --- | ---: | ---: | ---: | --- |
| SE-only | `fnspid_price_only_e20` | 8 | 0.5000 | 0.4905 | price sequence only |
| SE-only | `fnspid_structured_only_e20` | 8 | 0.5000 | 0.4127 | current heuristic evidence underperforms price-only |
| SE-only | `fnspid_llm_structured_e20` | 8 | 0.3750 | 0.3016 | LLM evidence cache works, but current state quality underperforms |
| LLM-prompt diagnostic | `fnspid_ic_news_l2_k3_retry` | 2 | 0.0000 | 0.0000 | API works, prompt over-predicts `up` |
| LLM-prompt diagnostic | `fnspid_ic_same_ticker_k3_l4` | 4 | 0.0000 | 0.0000 | same-ticker retrieval still over-predicts optimistic labels |

Interpretation: the FNSPID data pipeline is now usable, but the current raw
news LLM-prompt diagnostic is not a good main result. It is too easily driven
by headline sentiment such as "shares trading higher" while the label is the
next trading day's realized adjusted-close movement. For architecture
experiments, prediction should not depend directly on a label-producing API
call. The external LLM should be used as an evidence compressor with cached
outputs, or replaced by a local/frozen model with the same schema. The first
DeepSeek-generated FNSPID evidence cache is complete for the 40-sample pilot,
but it is not yet a positive result: support labels are biased optimistic
overall (`up`: 104, `down`: 65, `stable`: 31 across evidence items), and the
downstream SE-only model is below price-only. The next change should improve
the evidence prompt/schema, not change the original TimeCAP baseline.

### FNSPID Pipeline Commands

Rebuild the subset only if the raw FNSPID files change:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/build_subset.py
```

Train the deterministic heuristic structured-evidence control:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_structured_only.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_structured.jsonl \
  --run_name fnspid_structured_only_e20 \
  --epochs 20 \
  --device cuda
```

Train the price-only FNSPID control:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_structured_only.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_structured.jsonl \
  --run_name fnspid_price_only_e20 \
  --epochs 20 \
  --evidence_mode none \
  --device cuda
```

### FNSPID LLM Structured Evidence Cache

For the FNSPID pilot, the structured-evidence line now has a dedicated LLM
generator. It writes cached JSON states under
`experiments/time_series_multimodal_tta/cache/fnspid_llm_evidence/`, so the
first pass can call the API and later passes can reuse the cache. The original
TimeCAP in-context route remains unchanged and should be treated as the
baseline.

Generate or reuse cached evidence:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/generate_llm_evidence.py \
  --mode online \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_raw.jsonl \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_llm_structured.jsonl \
  --thinking_type disabled
```

Reuse cache without calling the API:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/generate_llm_evidence.py \
  --mode cached \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_raw.jsonl \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_llm_structured.jsonl
```

Then train the non-API structured-evidence model on the generated file:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_structured_only.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_llm_structured.jsonl \
  --run_name fnspid_llm_structured_e20 \
  --epochs 20 \
  --device cuda
```

### Reflection Pass

We also added a reflection workflow that rewrites the draft evidence state
before downstream training. It makes the evidence more conservative and
explicitly flags weak ticker specificity.

Current reflection cache:

```bash
experiments/time_series_multimodal_tta/cache/fnspid_llm_reflection/
```

Generate or reuse the reflection file:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/reflect_llm_evidence.py \
  --mode online \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_llm_structured.jsonl \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_llm_structured_reflect.jsonl \
  --thinking_type disabled
```

Train on reflected evidence:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_structured_only.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_llm_structured_reflect.jsonl \
  --run_name fnspid_llm_reflect_e20 \
  --epochs 20 \
  --device cuda
```

Observed effect on the 40-sample pilot:

- draft evidence support counts: `up 104 / down 65 / stable 31`
- reflected evidence support counts: `up 80 / down 59 / stable 61`
- reflected SE-only downstream: macro-F1 `0.3238`

This is still below the heuristic structured baseline, but it is slightly
better than the raw LLM evidence cache and confirms the reflection pass is
changing the evidence state.

### FNSPID TimeCAP-Style Adaptation

We also added an FNSPID TimeCAP-style adaptation that reuses the original
encoder/retrieval/in-context skeleton and does not use structured evidence:

1. train the original TimeCAP multimodal encoder architecture on FNSPID price
   windows plus plain text context
2. export all-split encoder embeddings
3. retrieve top-k training examples by cosine similarity
4. feed retrieved examples into the LLM in-context prompt

Runs are stored under:

```bash
experiments/time_series_multimodal_tta/runs_fnspid_timecap_encoder/
```

This adaptation defaults to `--news_cutoff previous_day`, which excludes
same-date news from the prompt text because many FNSPID news records only have
date-level timestamps. On the current 40-sample subset, that means only `66` of
`200` news references enter the text context; `134` same-day references are
held out to avoid ambiguous leakage.

Current 40-sample title-only adaptation run:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/run_strict_timecap_baseline.py \
  --epochs 20 \
  --batch_size 8 \
  --patience 5 \
  --run_name fnspid_strict_timecap_bert_price_plus_news_prevday_seed2026 \
  --device cuda
```

Current test-split results for the 40-sample title-only adaptation:

- encoder classifier: accuracy `0.3750`, macro-F1 `0.3000`, AUROC `0.8222`
- encoder embedding -> train-only retrieval -> LLM in-context prompt: accuracy
  `0.2500`, macro-F1 `0.1333`, parse failures `0`

Strict v2 title-only encoder run after fixing sample size, ticker contamination,
same-day news leakage, and empty `text` fields via title fallback:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/run_strict_timecap_baseline.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_raw.jsonl \
  --epochs 20 \
  --batch_size 16 \
  --patience 5 \
  --run_name fnspid_strict_v2_timecap_bert_price_plus_news_prevday_seed2026 \
  --skip_incontext \
  --device cuda
```

Current strict v2 title-only encoder test result: accuracy `0.2816`, macro-F1
`0.2774`, AUROC `0.5180`. This run is cleaner than the 40-sample pilot, but it
is not a paper-faithful TimeCAP text baseline: original TimeCAP uses
LLM-generated `gpt_summary` files, while these FNSPID rows provide headline
text only. The next paper-faithful adaptation should materialize a price-window
`gpt_summary`-style sample summary and run with `--text_mode timecap_summary`.

For the closest FNSPID analogue to original TimeCAP finance, first generate a
`gpt_summary`-style financial situation summary from each 20-market-day FNSPID
price window. This mirrors `dataset/finance/gpt_contextualize.ipynb`: the LLM
reads pipe-separated time-series indicators and writes a concise financial
report, without using labels or future returns.

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/materialize_timecap_sample_summary.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_raw.jsonl \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_timecap_price_summary.jsonl \
  --mode online \
  --continue_on_error
```

Then run the original TimeCAP-style encoder and retrieval path with
`--text_mode timecap_summary`, which switches the in-context prompt to the
original finance-summary wording:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/run_strict_timecap_baseline.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_timecap_price_summary.jsonl \
  --text_mode timecap_summary \
  --epochs 20 \
  --batch_size 16 \
  --patience 5 \
  --run_name fnspid_strict_v2_timecap_bert_price_gpt_summary_seed2026 \
  --skip_incontext \
  --device cuda
```

To add the retrieval + in-context prompt stage without retraining:

```bash
CUDA_VISIBLE_DEVICES=2 conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/run_strict_timecap_baseline.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_timecap_price_summary.jsonl \
  --text_mode timecap_summary \
  --epochs 20 \
  --batch_size 16 \
  --patience 5 \
  --run_name fnspid_strict_v2_timecap_bert_price_gpt_summary_seed2026 \
  --skip_train \
  --split test \
  --example_k 4 \
  --device cuda
```

Current `gpt_summary`-style FNSPID result:

- summary materialization: `516 / 516` rows written, empty summary count `0`,
  mean summary length `676.6` characters
- encoder classifier test: accuracy `0.3107`, macro-F1 `0.3055`, AUROC
  `0.5256`
- encoder retrieval + in-context test: accuracy `0.4466`, macro-F1 `0.3568`,
  parse failures `0`
- in-context prediction distribution: down `51`, stable `10`, up `42`; this
  fixes the earlier all-`up` prompt failure mode

The stricter v3 baseline tightens the FNSPID setup to match the original
TimeCAP finance protocol more closely:

- label threshold: `±1%` next-day adjusted-close return, matching original
  finance `decrease / neutral / increase`
- split: chronological `60% / 20% / 20%` train/val/test
- summary cache: reused the existing price-window summaries with `--mode cached`
  because only labels/splits changed; `516 / 516` summaries reused, `0`
  generated
- summary cache location:
  `experiments/time_series_multimodal_tta/cache/fnspid_timecap_sample_summary/fnspid_timecap_sample_summary_v1/deepseek-v4-flash`
- cache hit-rate improvement: price summaries now also mirror into
  `summaries/by_price/` using a content hash of the ticker/date/20-day price
  window and summary settings, so future dataset versions that only change
  labels, splits, or output paths can reuse the same summaries. The legacy
  sample-id cache path is still checked for backward compatibility; the v3
  cache currently has `516` by-price summary files.
- v3 audit: `516` samples; split train `310` / val `103` / test `103`;
  labels down `146` / stable `172` / up `198`

Build v3 with TimeCAP finance-style label/split settings:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/build_subset.py \
  --price_zip experiments/data/raw/fnspid/full_history.zip \
  --news_csv experiments/time_series_multimodal_tta/cache/fnspid_news_filter/strict_v2_news.csv \
  --tickers AAPL,MSFT,NVDA,AMZN,GOOGL,GOOG,TSLA,JPM,LLY,XOM \
  --history_days 20 \
  --lookback_days 7 \
  --max_news 5 \
  --news_cutoff previous_day \
  --anchor_mode price \
  --return_threshold 0.01 \
  --train_frac 0.6 \
  --val_frac 0.2 \
  --limit_per_ticker 60 \
  --sample_strategy recent \
  --raw_out experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_raw.jsonl \
  --ic_out experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_incontext.jsonl \
  --se_out experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_structured.jsonl \
  --audit_out experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_audit.json \
  --seed 2026
```

Materialize summaries from cache:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/materialize_timecap_sample_summary.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_raw.jsonl \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_timecap_price_summary.jsonl \
  --mode cached \
  --model deepseek-v4-flash \
  --continue_on_error
```

Run the stricter v3 encoder with original finance encoder hyperparameters
(`epochs=100`, `batch_size=16`, `seed=2020`, `n_heads=4`, `max_text_length=2048`):

```bash
CUDA_VISIBLE_DEVICES=2 conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/run_strict_timecap_baseline.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_timecap_price_summary.jsonl \
  --text_mode timecap_summary \
  --epochs 100 \
  --batch_size 16 \
  --learning_rate 0.0001 \
  --patience 5 \
  --seed 2020 \
  --max_text_length 2048 \
  --n_heads 4 \
  --run_name fnspid_strict_v3_timecap_bert_price_gpt_summary_seed2020 \
  --skip_incontext \
  --device cuda
```

Add TimeCAP-style retrieval + in-context prediction with original finance
`k=5`:

```bash
CUDA_VISIBLE_DEVICES=2 conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/run_strict_timecap_baseline.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_timecap_price_summary.jsonl \
  --text_mode timecap_summary \
  --epochs 100 \
  --batch_size 16 \
  --learning_rate 0.0001 \
  --patience 5 \
  --seed 2020 \
  --max_text_length 2048 \
  --n_heads 4 \
  --run_name fnspid_strict_v3_timecap_bert_price_gpt_summary_seed2020 \
  --skip_train \
  --split test \
  --example_k 5 \
  --temperature 0.7 \
  --max_tokens 2048 \
  --top_p 1.0 \
  --device cuda
```

Current stricter v3 result:

- encoder classifier test: accuracy `0.3786`, macro-F1 `0.3601`, AUROC
  `0.5616`
- encoder retrieval + in-context test: accuracy `0.3592`, macro-F1 `0.3401`,
  parse failures `0`
- in-context prediction distribution: down `55`, stable `10`, up `38`

### Modular FNSPID ReAct Evidence Pipeline

The title-only rows should be treated as event clues, not as article summaries.
The new ReAct evidence path keeps the strict TimeCAP baseline separate and adds
a modular LLM/tool pipeline:

1. `title_selection`: choose top-k candidate titles for each ticker/date.
2. `react_news_tools`: fetch the original URL, search the web when needed,
   fetch result URLs, and extract article text.
3. `event_extraction`: convert selected/enriched news into structured event
   evidence plus the existing `fnspid_llm_v1` evidence_state schema.
4. `reflection`: optional conservative rewrite using both original context and
   ReAct event/tool context.

All caches are under project-local disk paths:

```bash
experiments/time_series_multimodal_tta/cache/fnspid_llm_react/
experiments/time_series_multimodal_tta/cache/fnspid_react_tools/
```

Cache keys are intentionally content-oriented where possible:

- price-window summaries check the new `summaries/by_price/` content-hash path
  first, then fall back to the older sample-id path and mirror hits forward
- news-item summaries are keyed by `ticker + news_id + publish_date + title +
  enriched text + summary settings`, not by `sample_id` or `prediction_date`;
  this lets adjacent lookback windows reuse the same news-summary API result.
  On strict v3, the raw windows contain `2520` news references but only `1611`
  unique `(ticker, news_id)` pairs, so this avoids up to `909` repeated news
  summary calls before title-selection filtering.
- event extraction and reflection use canonical content-hash scopes while still
  checking their legacy parameter-scoped paths

LLM API KV/prefix-cache locality is also considered in the prompt layout:

- title selection, news summarization, event extraction, and reflection prompts
  put the stable task instructions, rules, and JSON schema before per-sample
  metadata and article/news payloads
- variable fields such as `sample_id`, `ticker`, `prediction_date`, candidate
  titles, article excerpts, and derived signals are appended near the end of
  the user message
- this keeps the longest common prefix stable across calls, which improves
  provider-side KV/prefix cache reuse for the API-backed agents

Offline article-body pool without LLM filtering:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/crawl_article_bodies.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_raw.jsonl \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_article_bodies_clean_v5.jsonl \
  --mode online \
  --sleep 0.05 \
  --timeout 20 \
  --continue_on_error \
  --flush_every 50
```

This crawls every unique URL in the raw FNSPID file directly. It does not use
LLM title selection. The extractor first tries structured page `articleBody`,
then falls back to article/main paragraphs. It removes boilerplate/ad snippets
such as subscription prompts, sign-in/cookie text, Benzinga Pro prompts,
headline-only marketing pages, IBD paywall/video pages, Cloudflare challenge
pages, and access-denied pages. Unusable pages are retained with
`quality_flags` so downstream scripts can audit why they were rejected.

Current recommended clean pool: `fnspid_strict_v3_article_bodies_clean_v5`.
It was regenerated from cached fetches after tightening the quality filters:

- raw news references: `2520`
- unique URLs crawled: `1488`
- unique usable article bodies: `605`
- news references with usable bodies after URL-level reuse: `1084`
- news references still using title fallback: `1436`
- usable URLs by major domain: Benzinga `571/1165`, TalkMarkets `34/36`,
  GuruFocus `0/181`, Zacks `0/84`, Investors.com `0/22`
- major rejection flags: headline-only article `586`, anti-bot/403 `181`,
  IBD paywalled excerpt `21`, HTTP 404 `7`
- article-body pool:
  `data/fnspid/fnspid_strict_v3_article_bodies_clean_v5.jsonl`
- raw-compatible body-attached file:
  `data/fnspid/fnspid_strict_v3_raw_with_article_bodies_clean_v5.jsonl`
- raw-compatible file with usable article text replacing `news_texts[].text`:
  `data/fnspid/fnspid_strict_v3_raw_text_article_bodies_clean_v5.jsonl`
- compatibility default paths
  `fnspid_strict_v3_article_bodies.jsonl`,
  `fnspid_strict_v3_raw_with_article_bodies.jsonl`, and
  `fnspid_strict_v3_raw_text_article_bodies.jsonl` have also been regenerated
  with the same clean-v5 rules.

Build the raw-compatible files from the pool:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/attach_article_bodies.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_raw.jsonl \
  --article_pool experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_article_bodies_clean_v5.jsonl \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_raw_text_article_bodies_clean_v5.jsonl \
  --min_article_chars 300 \
  --max_article_chars 8000 \
  --replace_text
```

Clean-body event-evidence inputs without LLM title selection:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/generate_react_evidence.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_raw_text_article_bodies.jsonl \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_react_cleanbody_deterministic_prevday_notools_compact.jsonl \
  --variant fnspid_react_cleanbody_deterministic_prevday_notools_compact_v1 \
  --mode online \
  --selection_mode deterministic \
  --tool_mode disabled \
  --reflection_mode none \
  --news_cutoff previous_day \
  --title_top_k 3 \
  --max_news_candidates 8 \
  --max_article_chars 2500 \
  --continue_on_error
```

This run uses the offline article-body pool and deterministic title ranking
only; it does not ask the LLM to choose titles and it does not perform web
search. The resulting file has 516 prediction samples. Selected news sources:
`718` article-body-pool references and `818` title-fallback references.

Clean-body deterministic multi-seed result on the same FNSPID split:

| Method | Test Acc. mean +/- std | Test Macro-F1 mean +/- std | Test AUROC mean +/- std | Notes |
| --- | ---: | ---: | ---: | --- |
| price only | 0.4408 +/- 0.0234 | 0.4341 +/- 0.0308 | 0.6251 +/- 0.0034 | seeds 2020-2024 |
| price + event timeline, append | 0.4272 +/- 0.0717 | 0.4172 +/- 0.0695 | 0.6067 +/- 0.0374 | single seed 2020 is strong, but the gain is not stable |
| price + event timeline, late_gate | 0.4117 +/- 0.0380 | 0.4031 +/- 0.0406 | 0.6062 +/- 0.0186 | lower variance than append but lower mean |

Per-seed deltas are saved in
`runs_fnspid_structured/fnspid_strict_v3_cleanbody_deterministic_event_ablation_multiseed_summary.json`.
Conclusion: the clean article-body pool improves input rigor, but the current
event branch should not yet be claimed as a robust main-method improvement over
price-only. It remains useful as a diagnostic/ablation branch until the event
encoder or training objective is made more stable.

Article-only event diagnostic:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/filter_event_timeline.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_react_cleanbody_deterministic_prevday_notools_compact.jsonl \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_react_cleanbody_deterministic_prevday_notools_compact_article_events.jsonl \
  --allowed_sources article \
  --max_events_per_day 3
```

The filter keeps only `event_timeline.events[].evidence_source == "article"`.
It removed `785` title-source events and kept `646` article-source events
across `438` event days. This stricter signal is weaker on the same five seeds:
Macro-F1 `0.3539 +/- 0.0457`, or `-0.0802 +/- 0.0581` versus price-only.
Summary:
`runs_fnspid_structured/fnspid_strict_v3_cleanbody_article_events_multiseed_summary.json`.
This rules out a simple "drop title fallback events" fix; the next model change
should address event sparsity and fusion stability directly.

Compact event-statistics and residual correction:

`train_structured_only.py` now supports a lower-variance event branch:

- `--event_mode stats` replaces daily event embeddings with compact
  time-decayed statistics over the last `1/3/5/20` market days.
- the statistics include raw event count, quality-weighted count, positive and
  negative event mass, net direction, article/title source mass,
  ticker-specific mass, high-relevance mass, and high-confidence mass.
- `--event_stats_tau` controls the exponential recency decay.
- `--fusion_mode residual_gate` keeps the price classifier as the main path and
  only adds `event_delta_scale * gate * event_delta_logits`.
- `--init_checkpoint ... --freeze_price_path` implements the conservative
  two-stage setting: load a price-only checkpoint, freeze the price path, and
  train only the event residual correction.

Representative two-stage command:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_structured_only.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_react_cleanbody_deterministic_prevday_notools_compact.jsonl \
  --run_name fnspid_strict_v3_cleanbody_deterministic_event_stats_tau2_residual_stage2_s01_e50_seed2024 \
  --evidence_mode none \
  --event_mode stats \
  --fusion_mode residual_gate \
  --event_stats_tau 2.0 \
  --event_delta_scale 0.1 \
  --init_checkpoint experiments/time_series_multimodal_tta/runs_fnspid_structured/fnspid_strict_v3_cleanbody_deterministic_price_only_e50_seed2024/best_model.pth \
  --freeze_price_path \
  --epochs 50 \
  --batch_size 32 \
  --learning_rate 3e-4 \
  --seed 2024 \
  --device cuda
```

Five-seed comparison:

| Method | Test Macro-F1 mean +/- std | Test AUROC mean +/- std | Notes |
| --- | ---: | ---: | --- |
| price only | 0.4341 +/- 0.0308 | 0.6251 +/- 0.0034 | same split, seeds 2020-2024 |
| event stats append | 0.4134 +/- 0.0185 | 0.6029 +/- 0.0126 | lower variance than timeline, but weaker |
| event stats residual, scratch | 0.4172 +/- 0.0182 | 0.6244 +/- 0.0097 | safer than append, AUROC recovers |
| event stats residual, stage2 frozen price | 0.4367 +/- 0.0244 | 0.6224 +/- 0.0064 | conservative residual correction; small mean F1 gain over price-only |

Summary:
`runs_fnspid_structured/fnspid_strict_v3_cleanbody_event_stats_residual_stage2_tau2_multiseed_summary.json`.
This is currently the cleanest version of the event method: the gain is small,
but the design prevents noisy events from overriding the price signal.

Dry run without API or network:

```bash
python experiments/time_series_multimodal_tta/src/fnspid/generate_react_evidence.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_raw.jsonl \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_react_dryrun.jsonl \
  --dry_run \
  --selection_mode deterministic \
  --tool_mode disabled \
  --limit 2
```

Cached-tool dry run, useful for checking the ReAct trace without network calls:

```bash
python experiments/time_series_multimodal_tta/src/fnspid/generate_react_evidence.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_raw.jsonl \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_react_dryrun_cachedtools.jsonl \
  --dry_run \
  --selection_mode deterministic \
  --tool_mode cached \
  --limit 1
```

Small online run with LLM title selection, web tools, event extraction, and
reflection:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/generate_react_evidence.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_raw.jsonl \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_react_events.jsonl \
  --mode online \
  --selection_mode llm \
  --tool_mode online \
  --reflection_mode online \
  --limit 20 \
  --continue_on_error
```

For the original TimeCAP text path, we can also materialize the selected news
summaries directly into `news_texts[].text`. This keeps the runner unchanged:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/materialize_timecap_news_text.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_raw.jsonl \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_timecap_news_summary.jsonl \
  --selection_mode llm \
  --summary_mode llm \
  --tool_mode online \
  --title_top_k 5 \
  --continue_on_error
```

Then run the strict TimeCAP encoder on the materialized text:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/run_strict_timecap_baseline.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v2_timecap_news_summary.jsonl \
  --text_mode price_plus_news \
  --news_cutoff previous_day \
  --news_chars 700 \
  --max_text_length 512 \
  --run_name fnspid_strict_v2_timecap_bert_price_plus_llm_news_summary_seed2026 \
  --skip_incontext \
  --device cuda
```

Problem-to-fix mapping:

| Problem | Fix | Verification |
| --- | --- | --- |
| Strict v2 title-only adaptation is clean but weak | Do not call it a true TimeCAP text baseline; use it as a title-only control | Summary remains under `runs_fnspid_timecap_encoder/` and audit shows `text_source=title_fallback` |
| FNSPID target rows have title-only text | Add title top-k selection and article enrichment before event extraction | Dry run writes `react_trace.title_selection` and `enriched_news_texts` |
| LLM may not browse or read URLs | Add deterministic `search_web`, `fetch_url`, and `extract_article_text` tools | `--tool_mode cached` records cache misses without network; `--tool_mode online` fills project-local caches |
| Some source URLs return promotional headline-only pages | Detect boilerplate/paywall text and keep it out of enriched article evidence | Tool trace marks `quality_flags=["boilerplate_or_paywall"]` and falls back to title/search |
| Web search can retrieve later articles about the same topic | Validate search-enriched articles by title similarity and parsed publication date; reject article dates after the original news date or prediction date | Tool trace marks `title_mismatch`, `article_date_after_news`, or `article_date_not_pre_prediction`; rejected search pages fall back to safer local/title evidence |
| Date-only FNSPID records make same-day news ambiguous | Add `--news_cutoff previous_day` to ReAct generation and use it for strict runs | v3 strict ReAct has `date_leaks_pub_ge_pred=0`; older 40-sample subset has 17 samples with no previous-day news and is treated as a sanity check only |
| Original TimeCAP finance reads `gpt_summary`, not raw windows/news | Generate `timecap_summary` from the 20-day FNSPID price window and use `--text_mode timecap_summary` | `materialize_timecap_sample_summary.py` writes `fnspid_strict_v2_timecap_price_summary.jsonl` |
| TimeCAP runner only reads `news_texts[].text` | Materialize selected LLM summaries back into that field in a new JSONL | `materialize_timecap_news_text.py` writes `fnspid_strict_v2_timecap_news_summary.jsonl` |
| Evidence prompt was monolithic | Split into title selection, tool enrichment, event extraction, and reflection modules | `generate_react_evidence.py` composes separate modules and writes per-stage cache files |
| Reflection ignored enriched context | Reflection now reads optional `event_evidence` and `enriched_news_texts` | Reflected rows include `evidence_state_initial`, `evidence_state`, and `reflection` |

Strict v3 ReAct + reflection generation:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/generate_react_evidence.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_raw.jsonl \
  --output experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_react_reflect_prevday_strictweb.jsonl \
  --variant fnspid_strict_v3_react_reflect_prevday_strictweb_v1 \
  --mode online \
  --selection_mode llm \
  --tool_mode online \
  --reflection_mode online \
  --news_cutoff previous_day \
  --title_top_k 3 \
  --max_news_candidates 8 \
  --retries 4 \
  --continue_on_error
```

Generation audit:

- records written: `516/516`, failures `0`
- split: train `310`, val `103`, test `103`
- selected/enriched news per sample: min `1`, max `3`, average `2.97`
- enriched source counts: title fallback `526`, original article URL `700`,
  search article `309`
- date leakage check: `0` selected news with `publish_date >= prediction_date`
- reflection support distribution changed from initial `down 827 / stable 708 /
  up 1045` to reflected `down 771 / stable 979 / up 830`

Strict v3 SE-only results with the same FNSPID split, model, optimizer, and
seed `2020`:

| Input | Run | Test Acc. | Test Macro-F1 | Test AUROC | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| price only | `fnspid_strict_v3_price_only_on_react_prevday_e50_seed2020` | 0.3301 | 0.3191 | 0.5260 | exact control on the same v3 records |
| heuristic structured evidence | `fnspid_strict_v3_heuristic_structured_e50_seed2020` | 0.4660 | 0.4628 | 0.6604 | strong non-LLM structured control |
| ReAct event evidence before reflection | `fnspid_strict_v3_react_initial_prevday_strictweb_e50_seed2020` | 0.4466 | 0.4432 | 0.6217 | event/tool pipeline helps over price-only |
| ReAct event evidence after reflection | `fnspid_strict_v3_react_reflect_prevday_strictweb_e50_seed2020` | 0.4272 | 0.4204 | 0.6097 | reflection is currently too conservative |

Interpretation: the full v3 run shows the modular ReAct evidence path is useful
relative to price-only, but the current LLM evidence is not yet stronger than
the deterministic heuristic evidence. Reflection reduces the earlier optimistic
support bias, but it also reduces downstream accuracy in this run, so the next
method iteration should make reflection selective rather than always rewriting
the evidence state.

FNSPID v3 add-on ablation for our structured-evidence model:

```bash
CUDA_VISIBLE_DEVICES=3 conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_structured_only.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_react_initial_prevday_strictweb.jsonl \
  --run_name fnspid_strict_v3_react_initial_gate_e50_seed2020 \
  --epochs 50 \
  --batch_size 32 \
  --learning_rate 0.0003 \
  --patience 8 \
  --seed 2020 \
  --fusion_mode gate_append \
  --device cuda
```

| Input / add-on | Run | Test Acc. | Test Macro-F1 | Test AUROC | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| ReAct initial, no add-on | `fnspid_strict_v3_react_initial_prevday_strictweb_e50_seed2020` | 0.4466 | 0.4432 | 0.6217 | base method line |
| + phase tokenization | `fnspid_strict_v3_react_initial_phase_e50_seed2020` | 0.3398 | 0.3222 | 0.6204 | hurts accuracy/F1 on this small FNSPID split |
| + frequency token | `fnspid_strict_v3_react_initial_freq_e50_seed2020` | 0.3301 | 0.3262 | 0.5483 | hurts; uses mean pooling after adding the frequency token |
| + evidence gate fusion | `fnspid_strict_v3_react_initial_gate_e50_seed2020` | 0.4660 | 0.4511 | 0.6589 | best LLM/ReAct variant in this run |
| + retrieval memory | `fnspid_strict_v3_react_initial_retrieval_e50_seed2020` | 0.4369 | 0.4188 | 0.6170 | overfits quickly; best epoch is 4 |
| + gate + retrieval memory | `fnspid_strict_v3_react_initial_gate_retrieval_e50_seed2020` | 0.4078 | 0.3833 | 0.6209 | retrieval cancels the gate gain |
| + phase + frequency + gate + retrieval | `fnspid_strict_v3_react_initial_all_addons_e50_seed2020` | 0.4369 | 0.4125 | 0.6210 | all add-ons together are not better than gate only |
| ReAct reflected + gate | `fnspid_strict_v3_react_reflect_gate_e50_seed2020` | 0.3883 | 0.3809 | 0.6064 | confirms reflection still hurts this pipeline |

Conclusion before event synchronization: keep `gate_append` as the only active
add-on from this ablation group. Phase tokenization, frequency token, and
retrieval memory should remain ablations unless they are redesigned for the
finance split. TTT is not included here because the current FNSPID classifier
does not yet have a rigorous self-supervised reconstruction head; adding it
needs a separate FNSPID TTT runner rather than a silent flag.

Event-synchronized ReAct evidence update:

The ReAct generator now materializes an `event_timeline` field using
`fnspid_event_timeline_v1`. It aligns extracted events to the 20 market days in
`x_price`; days without selected aligned events are explicitly represented as
`no_event`. This follows the EventTSF lesson that event information should be
time-aligned and compact, while the model-side implementation keeps `no_event`
as a zero event token to avoid swamping the small FNSPID split with learned null
embeddings.

Train with the strict synchronized event branch. To avoid double-counting the
same external news signal, `event_timeline` and `structured evidence` are
mutually exclusive by default in `train_structured_only.py`; use
`--evidence_mode none` for event-timeline experiments. The old combined setting
can still be run only as an explicit non-main ablation with
`--allow_external_overlap`.

```bash
CUDA_VISIBLE_DEVICES=2 conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_structured_only.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_react_initial_prevday_strictweb.jsonl \
  --run_name v3_react_initial_price_event_timeline_only_seed2020 \
  --price_features all \
  --evidence_mode none \
  --fusion_mode append \
  --event_mode timeline \
  --epochs 50 \
  --batch_size 32 \
  --learning_rate 0.0003 \
  --patience 8 \
  --seed 2020
```

| Variant | Run | Test Acc. | Test Macro-F1 | Test AUROC | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| structured evidence only | `v3_react_initial_gate_no_event_timeline_seed2020_rerun` | 0.4757 | 0.4559 | 0.6297 | price + LLM evidence_state; no event timeline |
| event timeline only | `v3_react_initial_price_event_timeline_only_seed2020` | 0.4951 | 0.4786 | 0.6543 | price + synchronized event timeline; no structured evidence |
| frequency branch + structured evidence, no event | `v3_react_initial_late_gate_freq_branch_no_event_seed2020` | 0.3689 | 0.3331 | 0.5684 | price/evidence/frequency towers only; overfits validation and fails on test |
| overlap ablation: structured evidence + event timeline | `v3_react_initial_gate_event_timeline_append_seed2020` | 0.5049 | 0.4937 | 0.6688 | not a strict main result because both branches use external/news evidence |

Interpretation: under the strict no-overlap setting, the synchronized event
timeline branch is stronger than the sample-level structured evidence branch on
this split. The overlap ablation remains useful diagnostically, but should not
be reported as the main method because it consumes the same external/news
signal twice.

Late-gate note: `--fusion_mode late_gate` keeps price, structured evidence,
frequency, and event representations as separate `d_model` towers and learns a
softmax gate over them instead of concatenating a large fused vector. It is a
cleaner architectural ablation, but the current FNSPID split still favors the
simpler `gate_append + event_timeline` fusion.

FNSPID v3 return-only feature ablation:

```bash
CUDA_VISIBLE_DEVICES=3 conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_structured_only.py \
  --input experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_react_initial_prevday_strictweb.jsonl \
  --run_name fnspid_strict_v3_return1d_only_react_append_e50_seed2020 \
  --price_features return_1d \
  --epochs 50 \
  --batch_size 32 \
  --learning_rate 0.0003 \
  --patience 8 \
  --seed 2020 \
  --device cuda
```

| Input features | Evidence / fusion | Run | Test Acc. | Test Macro-F1 | Test AUROC | Notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| all 9 price features | price only | `fnspid_strict_v3_price_only_on_react_prevday_e50_seed2020` | 0.3301 | 0.3191 | 0.5260 | original price-only control |
| `return_1d` only | price only | `fnspid_strict_v3_return1d_only_price_e50_seed2020` | 0.4466 | 0.4219 | 0.5969 | return history is a much cleaner price-only signal |
| all 9 price features | ReAct evidence append | `fnspid_strict_v3_react_initial_prevday_strictweb_e50_seed2020` | 0.4466 | 0.4432 | 0.6217 | original ReAct base |
| `return_1d` only | ReAct evidence append | `fnspid_strict_v3_return1d_only_react_append_e50_seed2020` | 0.4466 | 0.4428 | 0.6006 | almost matches 9-feature ReAct F1, lower AUROC |
| all 9 price features | ReAct evidence + gate | `fnspid_strict_v3_react_initial_gate_e50_seed2020` | 0.4660 | 0.4511 | 0.6589 | best current LLM/ReAct variant |
| `return_1d` only | ReAct evidence + gate | `fnspid_strict_v3_return1d_only_react_gate_e50_seed2020` | 0.4563 | 0.4445 | 0.6450 | close, but still below 9-feature gate |

Interpretation: `return_1d` alone is a strong and cleaner time-series signal on
this split. The full 9-feature input only clearly wins once structured evidence
and gate fusion are used, suggesting the extra OHLCV fields need evidence-aware
fusion or stronger normalization to avoid acting as noise.

Return-only add-on ablation using the same method modules as the main
experiment:

| Input features | Add-on | Run | Test Acc. | Test Macro-F1 | Test AUROC | Notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `return_1d` only | none, price only | `fnspid_strict_v3_return1d_only_price_e50_seed2020` | 0.4466 | 0.4219 | 0.5969 | time-series-only control |
| `return_1d` only | ReAct evidence append | `fnspid_strict_v3_return1d_only_react_append_e50_seed2020` | 0.4466 | 0.4428 | 0.6006 | structured evidence improves over price-only |
| `return_1d` only | phase tokenization | `fnspid_strict_v3_return1d_only_phase_e50_seed2020` | 0.4175 | 0.4057 | 0.6089 | hurts F1 on this split |
| `return_1d` only | frequency token | `fnspid_strict_v3_return1d_only_freq_e50_seed2020` | 0.4369 | 0.4221 | 0.6546 | helps AUROC but not F1 |
| `return_1d` only | gate append | `fnspid_strict_v3_return1d_only_react_gate_e50_seed2020` | 0.4563 | 0.4445 | 0.6450 | small F1 gain over append |
| `return_1d` only | retrieval memory | `fnspid_strict_v3_return1d_only_retrieval_e50_seed2020` | 0.4563 | 0.4535 | 0.6086 | best return-only Macro-F1 |
| `return_1d` only | gate + retrieval memory | `fnspid_strict_v3_return1d_only_gate_retrieval_e50_seed2020` | 0.4466 | 0.4442 | 0.6226 | combination does not beat retrieval alone |

Conclusion: under return-only inputs, retrieval memory is the strongest add-on
by Macro-F1, while frequency token mainly improves ranking/AUROC. Phase
tokenization is not useful for this short 20-day finance window. For the main
9-feature method, `gate_append` remains the best overall LLM/ReAct variant.

Observed issue: the current in-context prompt predicted `up` for all 8 test
samples. This is now a clean baseline failure mode rather than a structured
evidence failure mode.

For comparison, the older FNSPID-specific adapted path uses experiment-local
price/structured-evidence checkpoints rather than the original TimeCAP encoder
architecture. Runs are stored under:

```bash
experiments/time_series_multimodal_tta/runs_fnspid_timecap_incontext/
```

Current adapted-path test-split results:

- price-only retrieval encoder: accuracy `0.1250`, macro-F1 `0.0741`
- structured-evidence retrieval encoder: accuracy `0.2500`, macro-F1 `0.2444`

So the structured-evidence checkpoint does improve retrieval quality, but the
overall in-context prompt still needs work on FNSPID.

Run the adapted TimeCAP-style FNSPID prompt with the price-only encoder:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/run_timecap_incontext.py \
  --retrieval_encoder price \
  --checkpoint experiments/time_series_multimodal_tta/runs_fnspid_structured/fnspid_price_only_e20/best_model.pth \
  --split test \
  --example_k 4 \
  --prompt_mode price_plus_news \
  --run_name fnspid_timecap_ic_price_k4_test_real \
  --device cuda
```

Run the adapted TimeCAP-style FNSPID prompt with the reflected structured
encoder:

```bash
conda run -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/run_timecap_incontext.py \
  --retrieval_encoder structured \
  --encoder_input experiments/time_series_multimodal_tta/data/fnspid/fnspid_subset_llm_structured_reflect.jsonl \
  --checkpoint experiments/time_series_multimodal_tta/runs_fnspid_structured/fnspid_llm_reflect_e20/best_model.pth \
  --split test \
  --example_k 4 \
  --prompt_mode price_plus_news \
  --run_name fnspid_timecap_ic_structured_k4_test_real \
  --device cuda
```

Use `--dry_run` first when changing prompts or retrieval settings. Real API
runs write `responses.jsonl` and `metrics.json` under:

```bash
experiments/time_series_multimodal_tta/runs_fnspid_timecap_incontext/
```

### Next Recommended Steps

Do not mix the original TimeCAP in-context baseline with the structured
evidence line until each is stable on its own. The next useful order is:

1. Keep strict TimeCAP baseline fixed.
2. Improve FNSPID evidence schema and prompt to reduce optimistic `up` bias.
3. Rerun `price-only`, `LLM evidence`, and `reflected LLM evidence` SE-only
   models on the same split.
4. Only after SE-only improves, rerun the adapted TimeCAP-style in-context
   FNSPID path.
5. Scale FNSPID beyond the 40-sample pilot; the current test set has only 8
   samples, so metrics are too noisy for a paper claim.

### Paper-Ready Framing

The safest current framing is:

```text
We preserve TimeCAP's retrieval-based in-context skeleton and study whether
LLM-generated structured evidence states can replace generic textual summaries
as auditable, task-directed evidence. The strict TimeCAP reproduction is kept
as a baseline; FNSPID experiments are reported as an adapted financial-news
pilot using the same high-level retrieval and in-context design.
```

Avoid claiming that the FNSPID run is an unmodified TimeCAP baseline. It is a
TimeCAP-style adaptation.

## TimeCAP Finance Event-Context Adapter

For the original TimeCAP finance datasets, keep the method identical across
SP500 and Nikkei. Do not report a different modality or independently tuned
regularization per finance dataset as the main method. The current unified
finance recipe uses a test-time event-context adapter over the original
TimeCAP finance `gpt_summary` files:

- build controlled state/forward event fields from each finance summary
- cross event support with target-index momentum and a simple VIX/risk regime
- use the same adapter/head setting for both finance datasets

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/build_timecap_finance_controlled_events.py

conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_timecap_finance_logreg.py \
  --timecap_dataset finance_sp500 \
  --modalities evctx \
  --event_token_path experiments/time_series_multimodal_tta/data/timecap/finance_controlled_event_tokens.npz \
  --c_grid 0.001 \
  --run_name timecap_finance_sp500_controlled_evctx_sharedC001_seed2026

conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_timecap_finance_logreg.py \
  --timecap_dataset finance_nikkei \
  --modalities evctx \
  --event_token_path experiments/time_series_multimodal_tta/data/timecap/finance_controlled_event_tokens.npz \
  --c_grid 0.001 \
  --run_name timecap_finance_nikkei_controlled_evctx_sharedC001_seed2026
```

This streamlined finance path intentionally prunes these branches from the
main run: per-dataset modality selection, per-dataset `C` selection, neural
classifier head,
Transformer-internal frequency token, Transformer-internal frequency branch,
phase tokenization, retrieval memory, summary TF-IDF, and price+summary combo.
Other modalities remain available as explicit diagnostics with `--modalities`,
but they are not the default finance method.

Latest fixed-method finance test results:

| Dataset | Run | Accuracy | Macro-F1 | AUROC |
| --- | --- | ---: | ---: | ---: |
| finance_sp500 | `timecap_finance_sp500_controlled_evctx_sharedC001_seed2026` | 0.6235 | 0.4139 | 0.6305 |
| finance_nikkei | `timecap_finance_nikkei_controlled_evctx_sharedC001_seed2026` | 0.5709 | 0.4898 | 0.6793 |

Against the previous fixed `price` mainline, this unified adapter improves
SP500 from Macro-F1 `0.3662` / AUROC `0.5564` to `0.4139` / `0.6305`, and
Nikkei from `0.4111` / `0.5923` to `0.4898` / `0.6793`. The shared `C=0.001`
setting is deliberately conservative: it avoids letting the SP500 validation
window choose a more directional model that overfits its non-neutral class
mix.

Conservative expert-gated finance adapter ablation:

`train_timecap_finance_logreg.py --modalities expert_gate` trains two separate
experts, `price_freq` for market-state evidence and `evctx` for deterministic
event-context evidence. Validation then selects a context-expert mixture weight;
test labels are not used for selection. To avoid reacting to small validation
regime noise, the gate only mixes in the market expert when validation Macro-F1
beats the context expert by at least `--expert_gate_min_context_delta 0.02`;
otherwise it falls back to pure event-context.

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_timecap_finance_logreg.py \
  --timecap_dataset finance_sp500 \
  --modalities expert_gate \
  --event_token_path experiments/time_series_multimodal_tta/data/timecap/finance_controlled_event_tokens.npz \
  --c_grid 0.0003,0.001,0.003,0.01,0.03,0.1,0.3,1 \
  --expert_market_c_grid 0.0003,0.001,0.003,0.01,0.03,0.1,0.3,1 \
  --expert_context_c_grid 0.0003,0.001,0.003,0.01,0.03,0.1,0.3,1 \
  --expert_gate_grid 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1 \
  --run_name timecap_finance_sp500_expert_gate_conservative_clean_seed2026

conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_timecap_finance_logreg.py \
  --timecap_dataset finance_nikkei \
  --modalities expert_gate \
  --event_token_path experiments/time_series_multimodal_tta/data/timecap/finance_controlled_event_tokens.npz \
  --c_grid 0.0003,0.001,0.003,0.01,0.03,0.1,0.3,1 \
  --expert_market_c_grid 0.0003,0.001,0.003,0.01,0.03,0.1,0.3,1 \
  --expert_context_c_grid 0.0003,0.001,0.003,0.01,0.03,0.1,0.3,1 \
  --expert_gate_grid 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1 \
  --run_name timecap_finance_nikkei_expert_gate_conservative_clean_seed2026
```

| Dataset | Run | Gate Decision | Accuracy | Macro-F1 | AUROC |
| --- | --- | --- | ---: | ---: | ---: |
| finance_sp500 | `timecap_finance_sp500_expert_gate_conservative_clean_seed2026` | fallback to `evctx` | 0.6235 | 0.4139 | 0.6305 |
| finance_nikkei | `timecap_finance_nikkei_expert_gate_conservative_clean_seed2026` | 0.4 market / 0.6 context | 0.6032 | 0.5046 | 0.6677 |

This conservative gate is the strongest current finance expert ablation by
Macro-F1: it preserves the SP500 event-context result and improves Nikkei over
the shared-C event-context adapter. The AUROC tradeoff on Nikkei remains a
warning that market/context fusion is improving the selected class boundary more
than the full ranking.

Sample-wise reliability and rule gates were tested and pruned from the script.
They either fell back to `evctx` on SP500 or underperformed the conservative
global gate on Nikkei, so they add complexity without a stronger paper-facing
result.

### Event-Context TTA Fusion

The same controlled finance event tokens can also be used as a test-time
context adapter inside the existing TDA path. This branch does not call an LLM
and does not train the encoder; it aligns deterministic event evidence by
`sample_id`, converts state/forward support into a three-class probability
distribution, and fuses it with TDA using a validation-selected reliability
gate. `--selection_min_delta` is diagnostic only in the true-TTA reproduction
scripts: the selected row must be an effective non-base TTA configuration even
when its validation metric is below the base model.

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/ttt_structured_only.py \
  --method tda_event \
  --run_dir experiments/time_series_multimodal_tta/runs_fnspid_structured/timecap_finance_sp500_price_summary_freq_qwen_sigmoid_gated_e50_seed2022 \
  --timecap_dataset finance_sp500 \
  --k_values 5,10,20 \
  --alpha_values 0,0.25,0.5,1.0 \
  --temperature_values 0.1,0.2 \
  --confidence_threshold_values 0.0,0.5 \
  --event_context_beta_values 0,0.25,0.5,0.75 \
  --event_context_confidence_threshold_values 0.0,0.55 \
  --event_context_fusion_mode support_routed_reliability_mixture \
  --event_context_fallback_source tda \
  --reliable_gate_cache_mode prior_log_probs \
  --reliable_gate_cache_confidence_threshold_values 0.0,0.5 \
  --selection_min_delta 0.01 \
  --output experiments/time_series_multimodal_tta/runs_fnspid_structured/timecap_finance_sp500_price_summary_freq_qwen_sigmoid_gated_e50_seed2022/cache_tta_event_context_guarded.json

conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/ttt_structured_only.py \
  --method tda_event \
  --run_dir experiments/time_series_multimodal_tta/runs_fnspid_structured/timecap_finance_nikkei_price_summary_freq_qwen_sigmoid_gated_e50_seed2024 \
  --timecap_dataset finance_nikkei \
  --k_values 5,10,20 \
  --alpha_values 0,0.25,0.5,1.0 \
  --temperature_values 0.1,0.2 \
  --confidence_threshold_values 0.0,0.5 \
  --event_context_beta_values 0,0.25,0.5,0.75 \
  --event_context_confidence_threshold_values 0.0,0.55 \
  --event_context_fusion_mode support_routed_reliability_mixture \
  --event_context_fallback_source tda \
  --reliable_gate_cache_mode prior_log_probs \
  --reliable_gate_cache_confidence_threshold_values 0.0,0.5 \
  --selection_min_delta 0.01 \
  --output experiments/time_series_multimodal_tta/runs_fnspid_structured/timecap_finance_nikkei_price_summary_freq_qwen_sigmoid_gated_e50_seed2024/cache_tta_event_context_guarded.json
```

Earlier guarded TTA-event artifacts on the current encoder runs used a base
fallback and should be rerun before being cited as true-TTA reproduction:

| Dataset | Output | Selection | Accuracy | Macro-F1 | AUROC |
| --- | --- | --- | ---: | ---: | ---: |
| finance_sp500 | `cache_tta_event_context_guarded.json` | old base fallback, rerun needed | 0.6761 | 0.3815 | 0.5422 |
| finance_nikkei | `cache_tta_event_context_guarded.json` | old base fallback, rerun needed | 0.5385 | 0.3560 | 0.6065 |

Without the guard, the validation-selected TTA/event config slightly improved
accuracy or AUROC but reduced test Macro-F1. This means the current event
context evidence is useful as a standalone finance diagnostic head, but its
direct TDA fusion still needs a better reliability estimator before it should
be reported as the main TTA gain.

### Train-Time Event-Context Encoder Ablation

`train_structured_only.py` also supports treating controlled event-context
features as a normal train-time modality:

```bash
--event_context_mode append \
--event_context_path experiments/time_series_multimodal_tta/data/timecap/finance_controlled_event_tokens.npz
```

This is distinct from in-context reasoning: the event-context vector is a
deterministic feature extracted from the existing TimeCAP finance summaries and
is available on train/val/test. A first neural encoder ablation appends it to
the existing price+summary+frequency sigmoid-gated model.

| Dataset | Run | Loss | Accuracy | Macro-F1 | AUROC |
| --- | --- | --- | ---: | ---: | ---: |
| finance_sp500 | `timecap_finance_sp500_price_summary_freq_eventctx_sigmoid_gated_e50_seed2026` | weighted | 0.6802 | 0.3300 | 0.5348 |
| finance_nikkei | `timecap_finance_nikkei_price_summary_freq_eventctx_sigmoid_gated_e50_seed2026` | weighted | 0.6194 | 0.3259 | 0.5864 |
| finance_sp500 | `timecap_finance_sp500_price_summary_freq_eventctx_naive_wd001_seed2026` | naive | 0.7490 | 0.3199 | 0.5294 |
| finance_nikkei | `timecap_finance_nikkei_price_summary_freq_eventctx_naive_wd001_seed2026` | naive | 0.6437 | 0.3007 | 0.6026 |

These neural event-context runs are not competitive with the standalone
logistic event-context adapter. The sigmoid gate gives the event-context branch
high weight, but the neural head overfits the validation regime and still loses
direction-class Macro-F1 on test. Keep this as an ablation; do not use it as
the current finance mainline.

Frequency-modality ablation from the same runs:

| Dataset | Modality | Val Macro-F1 | Test Macro-F1 | Test AUROC |
| --- | --- | ---: | ---: | ---: |
| finance_sp500 | `freq` | 0.371 | 0.304 | 0.503 |
| finance_sp500 | `price_freq` | 0.375 | 0.327 | 0.560 |
| finance_nikkei | `freq` | 0.313 | 0.233 | 0.494 |
| finance_nikkei | `price_freq` | 0.470 | 0.394 | 0.578 |

Rule-based event-token diagnostic:

`build_timecap_finance_event_tokens.py` converts each original TimeCAP finance
`gpt_summary` into a transparent 37-dimensional event-token feature vector
without any LLM call. The tokens cover market trend, volatility/risk, global
equity, safe-haven gold, energy/oil, FX, macro-policy, polarity, target-index
sentences, and direction margins. The builder writes both a compact `.npz`
feature bank and an auditable JSONL file:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/build_timecap_finance_event_tokens.py
```

For future online finance generation, do not ask the LLM to produce free-form
financial phrasing and then parse it with keywords. Use the finance-only
closed-vocabulary JSON prompt in
`references/controlled_finance_event_prompt.md`; downstream code should read
only enum fields such as `asset`, `event_type`, `state_direction`,
`forward_direction`, `polarity_for_target`, and `state_phrase`. Free-form
`rationale` is for audit only and should not be used as a feature source. This
prompt is not portable to weather or healthcare; for those domains, keep the
same controlled-output protocol but define domain-specific enums and
direction/polarity rules.

The finance logreg head now accepts explicit event modalities:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_timecap_finance_logreg.py \
  --timecap_dataset finance_sp500 \
  --modalities price,freq,price_freq,event,price_event,freq_event,price_freq_event \
  --event_token_path experiments/time_series_multimodal_tta/data/timecap/finance_rule_event_tokens.npz \
  --run_name timecap_finance_sp500_event_token_ablation_seed2026

conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_timecap_finance_logreg.py \
  --timecap_dataset finance_nikkei \
  --modalities price,freq,price_freq,event,price_event,freq_event,price_freq_event \
  --event_token_path experiments/time_series_multimodal_tta/data/timecap/finance_rule_event_tokens.npz \
  --run_name timecap_finance_nikkei_event_token_ablation_seed2026
```

Current diagnostic result: event features run cleanly, but they are not yet a
validated main-method improvement. Validation still selects `price` for both
datasets in the non-text event ablation. There is weak test-only evidence worth
debugging: SP500 `event` reaches test Macro-F1 `0.386` and AUROC `0.576`, above
the selected `price` test Macro-F1 `0.366`; Nikkei `price_freq_event` reaches
test Macro-F1 `0.441`, above selected `price` test Macro-F1 `0.411`. Because
these are not selected by validation, keep this branch as diagnostic until the
event-token rules or validation protocol become stable.

Rule-token event-context diagnostic:

For comparison, `evctx` can also be built from the older keyword-count event
tokens. This is now a diagnostic baseline, not the preferred finance default:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_timecap_finance_logreg.py \
  --timecap_dataset finance_sp500 \
  --modalities evctx \
  --run_name timecap_finance_sp500_evctx_fixed_seed2026

conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_timecap_finance_logreg.py \
  --timecap_dataset finance_nikkei \
  --modalities evctx \
  --run_name timecap_finance_nikkei_evctx_fixed_seed2026
```

If `evctx` is mixed with other modalities and selected independently per
dataset, validation selects `price` for SP500 and `evctx` for Nikkei. Treat that
as a selector diagnostic only, not the main result.

| Dataset | Fixed modality | Val Macro-F1 | Test Macro-F1 | Test AUROC |
| --- | --- | ---: | ---: | ---: |
| finance_sp500 | `evctx` | 0.3258 | 0.3819 | 0.6010 |
| finance_nikkei | `evctx` | 0.4917 | 0.4908 | 0.6908 |

The optional validation-only class-prior calibration did not help on this
split. It either left SP500 unchanged or pushed Nikkei back toward `price_event`
and lower test Macro-F1, so keep it disabled in the default recipe.

Validation-selected controlled-event diagnostic on the original TimeCAP
finance `gpt_summary` files:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/build_timecap_finance_controlled_events.py

conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_timecap_finance_logreg.py \
  --timecap_dataset finance_sp500 \
  --modalities evctx \
  --event_token_path experiments/time_series_multimodal_tta/data/timecap/finance_controlled_event_tokens.npz \
  --run_name timecap_finance_sp500_controlled_evctx_seed2026

conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_timecap_finance_logreg.py \
  --timecap_dataset finance_nikkei \
  --modalities evctx \
  --event_token_path experiments/time_series_multimodal_tta/data/timecap/finance_controlled_event_tokens.npz \
  --run_name timecap_finance_nikkei_controlled_evctx_seed2026
```

| Dataset | Run | Accuracy | Macro-F1 | AUROC |
| --- | --- | ---: | ---: | ---: |
| finance_sp500 | `timecap_finance_sp500_controlled_evctx_seed2026` | 0.6235 | 0.4139 | 0.6305 |
| finance_nikkei | `timecap_finance_nikkei_controlled_evctx_seed2026` | 0.5668 | 0.4902 | 0.6843 |

This variant keeps the downstream `evctx` head fixed and only changes the
finance event source from keyword counts to controlled state/forward fields. It
improves SP500 over the previous rule-token `evctx` run and stays roughly flat
on Nikkei macro-F1. For the paper-facing finance default, prefer the shared
`C=0.001` adapter run above because it avoids per-dataset regularization
selection from a single validation window.

Sequence-level frequency gate trial:

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_structured_only.py \
  --timecap_dataset finance_sp500 \
  --evidence_mode none \
  --freq_mode sequence_gate \
  --epochs 50 \
  --batch_size 64 \
  --patience 8 \
  --run_name timecap_finance_sp500_sequence_freqgate_e50_seed2026

conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_structured_only.py \
  --timecap_dataset finance_nikkei \
  --evidence_mode none \
  --freq_mode sequence_gate \
  --epochs 50 \
  --batch_size 64 \
  --patience 8 \
  --run_name timecap_finance_nikkei_sequence_freqgate_e50_seed2026
```

This mode treats the RFFT vector as a whole-window periodicity/regime signal:
the price branch encodes the 20-day sequence, the frequency branch projects the
whole-window spectrum, and a learned gate injects that frequency context into
the final price embedding. It deliberately does not try to align frequency bins
to daily tokens.

| Dataset | Run | Accuracy | Macro-F1 | AUROC |
| --- | --- | ---: | ---: | ---: |
| finance_sp500 | `timecap_finance_sp500_sequence_freqgate_e50_seed2026` | 0.7126 | 0.3105 | 0.6656 |
| finance_nikkei | `timecap_finance_nikkei_sequence_freqgate_e50_seed2026` | 0.6761 | 0.2689 | 0.5493 |

Validation-selected class-bias calibration on the same neural logits:

| Dataset | Run | Accuracy | Macro-F1 | AUROC |
| --- | --- | ---: | ---: | ---: |
| finance_sp500 | `timecap_finance_sp500_sequence_freqgate_bias_calibrated_seed2026` | 0.6964 | 0.3046 | 0.6651 |
| finance_nikkei | `timecap_finance_nikkei_sequence_freqgate_bias_calibrated_seed2026` | 0.6680 | 0.3121 | 0.5505 |

The current read is that sequence-level frequency fusion is more useful as a
ranking/regime signal than as a raw neural class-boundary fix. It improves the
SP500 neural AUROC, and bias calibration helps Nikkei F1, but the streamlined
feature-level finance head remains the stronger Macro-F1 mainline for now.

Historical masked-reconstruction TTT trial for the finance/FNSPID structured
model:

This block records the older self-supervised TTT attempt. It is not the current
unified offline TDA/TTA protocol above, and the active
`src/fnspid/ttt_structured_only.py` entry point is now used for offline cache and
LLM-fusion evaluation rather than this older `--source_summary` interface.

```bash
conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/train_structured_only.py \
  --timecap_dataset finance_sp500 \
  --evidence_mode none \
  --freq_mode sequence_gate \
  --reconstruction_weight 0.01 \
  --reconstruction_mask_ratio 0.3 \
  --epochs 50 \
  --batch_size 64 \
  --patience 8 \
  --run_name timecap_finance_sp500_sequence_freqgate_ttt_recon_e50_seed2026

conda run --no-capture-output -n TimeCAP38 python experiments/time_series_multimodal_tta/src/fnspid/ttt_structured_only.py \
  --source_summary experiments/time_series_multimodal_tta/runs_fnspid_structured/timecap_finance_sp500_sequence_freqgate_ttt_recon_e50_seed2026/summary.json \
  --split test \
  --batch_size 64 \
  --ttt_steps 1 \
  --ttt_lr 1e-4 \
  --update_scope layernorm_sequence_gate \
  --run_name timecap_finance_sp500_sequence_freqgate_ttt_eval_seed2026
```

The TTT version adds a masked price-token reconstruction pretext task during
training, then adapts each test batch with the same self-supervised objective.
The default test-time update scope is intentionally small: price-encoder
LayerNorm parameters plus the sequence-frequency projection/gate. Labels are
not used during TTT updates.

| Dataset | Run | TTT? | Accuracy | Macro-F1 | AUROC |
| --- | --- | --- | ---: | ---: | ---: |
| finance_sp500 | `timecap_finance_sp500_sequence_freqgate_ttt_recon_e50_seed2026` | no | 0.7449 | 0.2846 | 0.6654 |
| finance_sp500 | `timecap_finance_sp500_sequence_freqgate_ttt_eval_seed2026` | yes | 0.7449 | 0.2846 | 0.6655 |
| finance_nikkei | `timecap_finance_nikkei_sequence_freqgate_ttt_recon_e50_seed2026` | no | 0.6761 | 0.2689 | 0.4539 |
| finance_nikkei | `timecap_finance_nikkei_sequence_freqgate_ttt_eval_seed2026` | yes | 0.6761 | 0.2689 | 0.4539 |

First-pass TTT is therefore implemented and runnable, but not yet the finance
mainline. It is best framed as a test-time self-supervision innovation point:
the model can adapt to the current sample's own price/frequency structure, but
the present finance classifier still needs validation-selected prediction
calibration before that adaptation can reliably improve Macro-F1.
