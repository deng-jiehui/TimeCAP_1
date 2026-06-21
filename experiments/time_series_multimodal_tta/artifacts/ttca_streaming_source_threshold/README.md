# TTCA Streaming Source-Threshold Artifacts

Primary curve run:

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/ttca_sparse_call_gate/ttca_sparse_call_gate_7ds_streaming_source_threshold_uncertainty_ablation_guard
```

Short locked run:

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/ttca_sparse_call_gate/ttca_sparse_call_gate_7ds_streaming_source_threshold_locked_static_base_released_incontext
```

This package records the source-calibrated streaming TTCA run. Unlike the old `topk` replay diagnostic, the first-stage call gate uses a fixed source-domain uncertainty threshold and applies it sample-by-sample on target. Nominal budgets therefore report realized target call rates.

Audit flags: `uses_transductive_target_call_ranking=false`, `supports_streaming_target_call_decisions=true`, `uses_source_test_labels_for_calibration=true`. Source test labels are used only because released in-context LLM predictions are test-split only; this remains a diagnostic compromise that must be stated in writing.

Main threshold: binary `0.50`, multi-class `0.55`.

Files:

- `ttca_streaming_unweighted.md/csv`
- `ttca_streaming_weighted.md/csv`
- `ttca_streaming_curve.md/csv`
- `ttca_streaming_by_dataset.md/csv`
- `summary_selected.json`

Bootstrap outputs in the primary run directory:

- `bootstrap_ci_main30.md/csv/json`
- `bootstrap_ci_main50.md/csv/json`
- `bootstrap_ci_uncertainty30.md/csv/json`
- `bootstrap_ci_uncertainty50.md/csv/json`

Main CI snapshot:

| policy | unweighted F1 | weighted F1 | unweighted AUROC | weighted AUROC |
| --- | --- | --- | --- | --- |
| main 30% | 0.6728 [0.6477, 0.6944] | 0.6159 [0.5912, 0.6382] | 0.7570 [0.7318, 0.7799] | 0.7048 [0.6750, 0.7318] |
| main 50% | 0.6655 [0.6397, 0.6876] | 0.6065 [0.5808, 0.6291] | 0.7310 [0.7049, 0.7557] | 0.6716 [0.6413, 0.7007] |
| uncertainty-only 30% | 0.6444 [0.6185, 0.6678] | 0.6030 [0.5805, 0.6243] | 0.7546 [0.7319, 0.7758] | 0.7012 [0.6734, 0.7277] |
| uncertainty-only 50% | 0.6421 [0.6158, 0.6651] | 0.5946 [0.5710, 0.6161] | 0.7358 [0.7130, 0.7570] | 0.6728 [0.6446, 0.7005] |

Guard note: the streaming JS guard is diagnostic only for now. At 50% on `weather_sf`, batch `js_cap` is better than the sequential guard (`0.6340` vs `0.5757` F1), while uncertainty-only adoption is best on that target (`0.6572`). Treat distribution memory as an open design problem rather than a locked main protocol.

No-regression candidate: `ttca_sparse_call_gate_7ds_guard_cap003_trigger034_no_regression`. This run keeps the other six datasets unchanged and only starts capping `weather_sf` once uncapped JS drift is already above the trigger. In the focused 30%/40%/50%/100% bootstrap snapshot, 30% and 40% stay identical to the main policy, while 50% and 100% improve on `weather_sf` without any negative delta elsewhere.
