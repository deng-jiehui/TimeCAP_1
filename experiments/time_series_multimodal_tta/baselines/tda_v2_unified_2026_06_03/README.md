# TDA v2 Unified Baseline

Frozen on 2026-06-03 before changing the TTT architecture.

This snapshot records the current unified TDA/TTA baseline:

```text
base encoder/head logits
+ deterministic evidence-context adapter
-> TDA/cache adapter
-> test-only in-context TTA
```

Protocol constraints:

- `protocol_scope=main`
- `unified_tta_ttt_protocol.version=test_time_incontext_tta_v2`
- In-context is applied only on the `test` split.
- LLM predictions are not used for training or validation.
- Validation is used only for non-LLM adapter/model-selection choices.
- Finance TDA/cache is enabled but protected by validation-gated activation; if the nonzero cache adapter is not reliable enough, it reduces to identity.

## Contents

- `artifacts/`: frozen main artifacts for the 7 dataset runs.
- `artifacts/evidence_context_features.npz`: deterministic evidence-context feature bank used by v2.
- `artifacts/finance_controlled_event_tokens.npz`: controlled finance event-token bank used by Finance.
- `code_snapshot/`: script snapshots corresponding to this baseline.
- `metrics.md`: Macro-F1 and AUROC result tables.
- `manifest.json`: machine-readable artifact index and protocol summary.

## Reproduce Current Main Protocol

From the repository root:

```bash
/disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_unified_tta_ttt.py --action audit --strict --show_warnings
/disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/summarize_offline_tda_incontext.py
```

Use this directory as the fixed comparison point for later TTT architecture experiments.
