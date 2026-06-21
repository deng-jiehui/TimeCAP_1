from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

FNSPID_ROOT = Path(__file__).resolve().parent
SRC_ROOT = FNSPID_ROOT.parent
if str(FNSPID_ROOT) not in sys.path:
    sys.path.insert(0, str(FNSPID_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from run_collaboration_router_lodo_gate import (  # noqa: E402
    DOMAIN_GROUPS,
    dataset_domain,
    prepare_dataset,
    source_names_for_target,
    target_oracle,
    target_single_metrics,
)
from run_collaboration_router_oracle import (  # noqa: E402
    markdown_table,
    mean_or_none,
    metrics_for,
    value_delta,
    weighted_mean_or_none,
    write_csv,
    write_json,
    write_jsonl,
    write_text,
)
from run_conflict_reflection_pilot import (  # noqa: E402
    DATASET_RUN_DIRS,
    DEFAULT_RUNS_ROOT,
    REPO_ROOT,
    label_name,
)
from run_ttca_sparse_gate import (  # noqa: E402
    build_source_calibration,
    cap_selection_by_js_drift,
    encoder_uncertainty,
    evaluate_sparse_policy,
    lookup_calibration_scores,
    selected_js_drift,
)


DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_fnspid_structured"
    / "ttca_sparse_call_gate"
)

TABLE_FIELDS = [
    "dataset",
    "target_domain",
    "n",
    "source_datasets",
    "default_expert",
    "call_gate_mode",
    "call_scorer",
    "call_budget",
    "call_budget_n",
    "call_eligible_n",
    "source_call_threshold",
    "source_call_threshold_source_n",
    "source_call_threshold_source_called_n",
    "source_call_threshold_source_called_rate",
    "called_n",
    "called_rate",
    "called_conflict_n",
    "called_conflict_rate",
    "adoption_mode",
    "adoption_value",
    "task_type_binary_threshold",
    "task_type_multi_threshold",
    "resolved_adoption_threshold",
    "js_drift_cap",
    "js_drift_cap_trigger",
    "selected_js_drift_vs_default",
    "pre_cap_switch_n",
    "selected_switch_n",
    "selected_switch_rate",
    "selected_call_to_switch_rate",
    "encoder_f1",
    "llm_f1",
    "best_single_f1",
    "selected_f1",
    "oracle_f1",
    "selected_delta_vs_encoder_f1",
    "selected_delta_vs_llm_f1",
    "selected_delta_vs_best_single_f1",
    "oracle_gap_f1",
    "selected_oracle_capture_f1",
    "selected_acc",
    "selected_auroc",
    "selected_correct_switches",
    "selected_harmful_switches",
    "selected_neutral_switches",
    "conflict_n",
    "conflict_ratio",
    "conflict_encoder_acc",
    "conflict_llm_acc",
    "conflict_selected_acc",
    "conflict_oracle_acc",
]

SAMPLE_FIELDS = [
    "dataset",
    "sample_id",
    "call_gate_mode",
    "call_scorer",
    "call_budget",
    "source_call_threshold",
    "adoption_mode",
    "adoption_value",
    "task_type_binary_threshold",
    "task_type_multi_threshold",
    "resolved_adoption_threshold",
    "js_drift_cap",
    "js_drift_cap_trigger",
    "called_llm",
    "eligible_conflict_after_call",
    "selected_switch",
    "call_score",
    "coarse_source_gain",
    "coarse_source_precision",
    "source_gain",
    "source_precision",
    "selected_js_drift_vs_default",
    "y_true",
    "y_true_label",
    "encoder_pred",
    "encoder_label",
    "llm_pred",
    "llm_label",
    "selected_pred",
    "selected_label",
    "selected_probs",
    "selected_correct",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a TTCA sparse LLM-call diagnostic. The first-stage call gate uses "
            "only encoder-side target signals plus source-domain coarse calibration; "
            "the second-stage adoption gate uses LLM predictions only for called samples."
        )
    )
    parser.add_argument(
        "--datasets",
        default="finance_sp500,finance_nikkei,weather_ny,weather_sf,weather_hs,healthcare_positive,healthcare_mortality",
    )
    parser.add_argument("--runs_root", default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default="ttca_sparse_call_gate_7ds_static_base_released_incontext")
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--source_group_mode",
        choices=["all", "domain"],
        default="domain",
        help="Source datasets used for source calibration.",
    )
    parser.add_argument(
        "--call_scorers",
        default="uncertainty,coarse_gain_x_uncertainty,coarse_precision_x_uncertainty",
        help=(
            "Comma-separated first-stage call scorers. Supported: uncertainty, "
            "coarse_gain_x_uncertainty,coarse_precision_x_uncertainty."
        ),
    )
    parser.add_argument(
        "--call_gate_modes",
        default="topk",
        help=(
            "Comma-separated call gate modes. topk is the old transductive target "
            "top-k replay diagnostic. source_threshold calibrates a fixed score "
            "threshold from source datasets and applies it sample-by-sample on target."
        ),
    )
    parser.add_argument(
        "--call_budgets",
        default="0.05,0.10,0.20,0.30,0.50,1.00",
        help="Comma-separated fractions of all target samples allowed to call the LLM.",
    )
    parser.add_argument(
        "--precision_thresholds",
        default="0.55,0.60",
        help="Comma-separated source precision thresholds for post-call LLM adoption.",
    )
    parser.add_argument(
        "--task_type_thresholds",
        default="",
        help=(
            "Optional comma-separated binary:multi threshold pairs, e.g. 0.45:0.55. "
            "Binary vs multi-class is known from the label space and does not use target labels."
        ),
    )
    parser.add_argument(
        "--js_drift_caps",
        default="",
        help=(
            "Optional comma-separated Jensen-Shannon drift caps. For each policy, "
            "write an additional precision_threshold_js_cap variant."
        ),
    )
    parser.add_argument(
        "--js_drift_cap_triggers",
        default="",
        help=(
            "Optional comma-separated pre-cap Jensen-Shannon drift triggers. When set, "
            "also write *_js_cap_triggered variants that apply a JS cap only if the "
            "uncapped selected prediction drift is at least the trigger."
        ),
    )
    parser.add_argument("--n_bins", type=int, default=3)
    parser.add_argument("--min_bucket_n", type=int, default=5)
    parser.add_argument("--smoothing", type=float, default=2.0)
    parser.add_argument(
        "--write_called_samples",
        action="store_true",
        default=False,
        help="Write called samples to samples.jsonl. By default only switched samples are written.",
    )
    parser.add_argument(
        "--write_all_samples",
        action="store_true",
        default=False,
        help="Write all sample decisions for every policy row.",
    )
    parser.add_argument(
        "--include_adoption_ablations",
        action="store_true",
        default=False,
        help=(
            "Also evaluate post-call ablations: adopting every called conflict, "
            "and adopting called conflicts selected only by encoder uncertainty "
            "without source-precision filtering."
        ),
    )
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_threshold_pair_csv(value: str) -> list[tuple[float, float]]:
    pairs: list[tuple[float, float]] = []
    for item in split_csv(value):
        if ":" not in item:
            raise ValueError(f"Task-type threshold pair must use binary:multi format, got {item!r}")
        binary, multi = item.split(":", 1)
        pairs.append((float(binary.strip()), float(multi.strip())))
    return pairs


def bin_values(values: np.ndarray, edges: list[float]) -> np.ndarray:
    if not edges:
        return np.zeros(values.shape[0], dtype=int)
    return np.searchsorted(np.asarray(edges, dtype=float), values.astype(float), side="right").astype(int)


def coarse_source_scores_no_target_llm(
    arrays: dict[str, Any],
    calibration: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    entropy_bins = bin_values(arrays["encoder_entropy"], calibration["entropy_edges"])
    margin_bins = bin_values(arrays["encoder_margin"], calibration["margin_edges"])
    coarse_keys = [f"e={int(e)}|m={int(m)}" for e, m in zip(entropy_bins, margin_bins)]
    gains = np.zeros(arrays["y_true"].shape[0], dtype=float)
    precisions = np.full(arrays["y_true"].shape[0], 0.5, dtype=float)
    coarse_table = calibration["scores"].get("coarse", {})
    global_row = calibration["scores"]["global"]["global"]
    min_bucket_n = int(calibration["min_bucket_n"])
    for idx, key in enumerate(coarse_keys):
        row = coarse_table.get(key)
        if row is None or int(row.get("n", 0)) < min_bucket_n:
            row = global_row
        gains[idx] = float(row["expected_gain"])
        precisions[idx] = float(row["precision"])
    return gains, precisions, coarse_keys


def conflict_mask(arrays: dict[str, Any]) -> np.ndarray:
    return arrays["llm_covered"] & (arrays["encoder_pred"] != arrays["llm_pred"])


def select_top_k(scores: np.ndarray, eligible: np.ndarray, budget_n: int) -> np.ndarray:
    selected = np.zeros(scores.shape[0], dtype=bool)
    eligible_indices = np.flatnonzero(eligible)
    if budget_n <= 0 or eligible_indices.shape[0] == 0:
        return selected
    order = sorted(eligible_indices.tolist(), key=lambda idx: (-float(scores[idx]), int(idx)))
    chosen = order[: min(int(budget_n), len(order))]
    selected[np.asarray(chosen, dtype=int)] = True
    return selected


def source_threshold_for_budget(
    scores: np.ndarray,
    eligible: np.ndarray,
    budget_fraction: float,
) -> tuple[float | None, int, int, float]:
    eligible_scores = np.asarray(scores[eligible], dtype=float)
    source_n = int(eligible_scores.shape[0])
    if source_n == 0 or float(budget_fraction) <= 0.0:
        return None, source_n, 0, 0.0
    if float(budget_fraction) >= 1.0:
        threshold = float(np.min(eligible_scores))
    else:
        budget_n = int(math.ceil(float(source_n) * float(budget_fraction)))
        if budget_n <= 0:
            return None, source_n, 0, 0.0
        ordered = np.sort(eligible_scores)[::-1]
        threshold = float(ordered[min(budget_n, source_n) - 1])
    source_called_n = int((eligible_scores >= threshold).sum())
    source_called_rate = float(source_called_n) / float(source_n) if source_n else 0.0
    return threshold, source_n, source_called_n, source_called_rate


def threshold_for_fraction(
    scores: np.ndarray,
    eligible: np.ndarray,
    fraction: float,
) -> float | None:
    threshold, _source_n, _called_n, _called_rate = source_threshold_for_budget(scores, eligible, fraction)
    return threshold


def source_call_score_distribution(
    source_data: dict[str, dict[str, Any]],
    scorer: str,
    calibration: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    score_parts: list[np.ndarray] = []
    eligible_parts: list[np.ndarray] = []
    for data in source_data.values():
        arrays = data["arrays"]
        coarse_gain, coarse_precision, _coarse_keys = coarse_source_scores_no_target_llm(arrays, calibration)
        scores, eligible = call_scores(arrays, scorer, coarse_gain, coarse_precision)
        score_parts.append(scores)
        eligible_parts.append(eligible)
    if not score_parts:
        return np.empty((0,), dtype=float), np.empty((0,), dtype=bool)
    return np.concatenate(score_parts, axis=0), np.concatenate(eligible_parts, axis=0)


def source_uncertainty_conflict_distribution(
    source_data: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    score_parts: list[np.ndarray] = []
    eligible_parts: list[np.ndarray] = []
    for data in source_data.values():
        arrays = data["arrays"]
        score_parts.append(encoder_uncertainty(arrays))
        eligible_parts.append(conflict_mask(arrays))
    if not score_parts:
        return np.empty((0,), dtype=float), np.empty((0,), dtype=bool)
    return np.concatenate(score_parts, axis=0), np.concatenate(eligible_parts, axis=0)


def streaming_js_guard_selection(
    arrays: dict[str, Any],
    default_expert: str,
    selected: np.ndarray,
    scores: np.ndarray,
    cap: float,
    num_classes: int,
) -> np.ndarray:
    guarded = np.zeros_like(selected, dtype=bool)
    if float(cap) < 0.0:
        return guarded
    for idx in np.flatnonzero(selected):
        candidate = guarded.copy()
        candidate[idx] = True
        if selected_js_drift(arrays, default_expert, candidate, num_classes) <= float(cap) + 1e-12:
            guarded[idx] = True
    return guarded


def triggered_js_cap_selection(
    arrays: dict[str, Any],
    default_expert: str,
    selected: np.ndarray,
    scores: np.ndarray,
    cap: float,
    trigger: float,
    num_classes: int,
) -> np.ndarray:
    pre_cap_drift = selected_js_drift(arrays, default_expert, selected, num_classes)
    if pre_cap_drift < float(trigger) - 1e-12:
        return selected.copy()
    return cap_selection_by_js_drift(arrays, default_expert, selected, scores, cap, num_classes)


def call_scores(
    arrays: dict[str, Any],
    scorer: str,
    coarse_gain: np.ndarray,
    coarse_precision: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    uncertainty = encoder_uncertainty(arrays)
    if scorer == "uncertainty":
        return uncertainty, np.ones(arrays["y_true"].shape[0], dtype=bool)
    if scorer == "coarse_gain_x_uncertainty":
        score = np.maximum(coarse_gain, 0.0) * (0.5 + 0.5 * uncertainty) + 1e-6 * uncertainty
        return score, coarse_gain > 0.0
    if scorer == "coarse_precision_x_uncertainty":
        score = coarse_precision * (0.5 + 0.5 * uncertainty) + 1e-6 * uncertainty
        return score, coarse_gain > 0.0
    raise ValueError(f"Unsupported call scorer: {scorer}")


def oracle_capture(value: float | None, baseline: float | None, oracle: float | None) -> float | None:
    if value is None or baseline is None or oracle is None:
        return None
    denom = oracle - baseline
    if denom <= 1e-12:
        return None
    return float((value - baseline) / denom)


def selected_probability_matrix(
    arrays: dict[str, Any],
    default_expert: str,
    selected: np.ndarray,
) -> np.ndarray:
    if default_expert == "encoder":
        default_probs = arrays["encoder_probs"]
        alt_probs = arrays["llm_probs"]
    elif default_expert == "llm":
        default_probs = arrays["llm_probs"]
        alt_probs = arrays["encoder_probs"]
    else:
        raise ValueError(f"Unsupported default expert: {default_expert}")
    probs = np.asarray(default_probs, dtype=float).copy()
    probs[selected] = np.asarray(alt_probs, dtype=float)[selected]
    return probs


def auroc_or_none(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> float | None:
    try:
        if int(num_classes) == 2:
            return float(roc_auc_score(y_true, probs[:, 1]))
        return float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        return None


def analyze_dataset(
    target_name: str,
    target_data: dict[str, Any],
    source_data: dict[str, dict[str, Any]],
    call_gate_modes: list[str],
    call_scorers: list[str],
    call_budgets: list[float],
    precision_thresholds: list[float],
    task_type_thresholds: list[tuple[float, float]],
    js_drift_caps: list[float],
    js_drift_cap_triggers: list[float],
    n_bins: int,
    min_bucket_n: int,
    smoothing: float,
    write_called_samples: bool,
    write_all_samples: bool,
    include_adoption_ablations: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    default_expert = "encoder"
    arrays = target_data["arrays"]
    n_samples = int(arrays["y_true"].shape[0])
    source_names = ",".join(source_data.keys())
    calibration = build_source_calibration(
        target_name,
        source_data,
        default_expert,
        n_bins,
        min_bucket_n,
        smoothing,
    )
    source_gain, source_precision, _used_levels, _used_keys = lookup_calibration_scores(
        arrays,
        default_expert,
        calibration,
    )
    coarse_gain, coarse_precision, coarse_keys = coarse_source_scores_no_target_llm(arrays, calibration)

    single = target_single_metrics(target_data)
    oracle_pred, _oracle_sources, oracle_metrics = target_oracle(target_data)
    encoder_f1 = single["encoder"]["f1_macro"]
    llm_f1 = single["llm"]["f1_macro"]
    best_single_f1 = max(encoder_f1, llm_f1)
    conflict = conflict_mask(arrays)
    conflict_encoder_acc = metrics_for(
        arrays["y_true"][conflict],
        arrays["encoder_pred"][conflict],
        target_data["num_classes"],
    )["accuracy"]
    conflict_llm_acc = metrics_for(
        arrays["y_true"][conflict],
        arrays["llm_pred"][conflict],
        target_data["num_classes"],
    )["accuracy"]
    conflict_oracle_acc = metrics_for(
        arrays["y_true"][conflict],
        oracle_pred[conflict],
        target_data["num_classes"],
    )["accuracy"]

    table_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    source_uncertainty_scores, source_uncertainty_conflicts = source_uncertainty_conflict_distribution(source_data)

    def append_policy(
        call_gate_mode: str,
        call_scorer: str,
        call_score: np.ndarray,
        call_eligible: np.ndarray,
        requested_call_budget: float,
        requested_call_budget_n: int,
        source_call_threshold: float | None,
        source_call_threshold_source_n: int | None,
        source_call_threshold_source_called_n: int | None,
        source_call_threshold_source_called_rate: float | None,
        called: np.ndarray,
        selected: np.ndarray,
        adoption_mode: str,
        adoption_value: float,
        resolved_adoption_threshold: float | None,
        task_type_binary_threshold: float | None = None,
        task_type_multi_threshold: float | None = None,
        js_drift_cap: float | None = None,
        js_drift_cap_trigger: float | None = None,
        pre_cap_switch_n: int | None = None,
    ) -> None:
        evaluation = evaluate_sparse_policy(target_data, default_expert, selected)
        selected_probs = selected_probability_matrix(arrays, default_expert, selected)
        selected_f1 = evaluation["metrics"]["f1_macro"]
        selected_conflict = conflict & called
        drift = selected_js_drift(arrays, default_expert, selected, target_data["num_classes"])
        called_n = int(called.sum())
        switch_n = int(evaluation["switch_n"])
        row = {
            "dataset": target_name,
            "target_domain": dataset_domain(target_name),
            "n": n_samples,
            "source_datasets": source_names,
            "default_expert": default_expert,
            "call_gate_mode": call_gate_mode,
            "call_scorer": call_scorer,
            "call_budget": float(requested_call_budget),
            "call_budget_n": int(requested_call_budget_n),
            "call_eligible_n": int(call_eligible.sum()),
            "source_call_threshold": source_call_threshold,
            "source_call_threshold_source_n": source_call_threshold_source_n,
            "source_call_threshold_source_called_n": source_call_threshold_source_called_n,
            "source_call_threshold_source_called_rate": source_call_threshold_source_called_rate,
            "called_n": called_n,
            "called_rate": float(called.mean()) if called.size else 0.0,
            "called_conflict_n": int(selected_conflict.sum()),
            "called_conflict_rate": float(selected_conflict.sum()) / float(conflict.sum()) if int(conflict.sum()) else 0.0,
            "adoption_mode": adoption_mode,
            "adoption_value": float(adoption_value),
            "task_type_binary_threshold": task_type_binary_threshold,
            "task_type_multi_threshold": task_type_multi_threshold,
            "resolved_adoption_threshold": None
            if resolved_adoption_threshold is None
            else float(resolved_adoption_threshold),
            "js_drift_cap": js_drift_cap,
            "js_drift_cap_trigger": js_drift_cap_trigger,
            "selected_js_drift_vs_default": drift,
            "pre_cap_switch_n": pre_cap_switch_n,
            "selected_switch_n": switch_n,
            "selected_switch_rate": evaluation["switch_rate"],
            "selected_call_to_switch_rate": float(switch_n) / float(called_n) if called_n else 0.0,
            "encoder_f1": encoder_f1,
            "llm_f1": llm_f1,
            "best_single_f1": best_single_f1,
            "selected_f1": selected_f1,
            "oracle_f1": oracle_metrics["f1_macro"],
            "selected_delta_vs_encoder_f1": value_delta(selected_f1, encoder_f1),
            "selected_delta_vs_llm_f1": value_delta(selected_f1, llm_f1),
            "selected_delta_vs_best_single_f1": value_delta(selected_f1, best_single_f1),
            "oracle_gap_f1": value_delta(oracle_metrics["f1_macro"], best_single_f1),
            "selected_oracle_capture_f1": oracle_capture(selected_f1, best_single_f1, oracle_metrics["f1_macro"]),
            "selected_acc": evaluation["metrics"]["accuracy"],
            "selected_auroc": auroc_or_none(arrays["y_true"], selected_probs, target_data["num_classes"]),
            "selected_correct_switches": evaluation["correct_switches"],
            "selected_harmful_switches": evaluation["harmful_switches"],
            "selected_neutral_switches": evaluation["neutral_switches"],
            "conflict_n": int(conflict.sum()),
            "conflict_ratio": float(conflict.mean()) if conflict.size else 0.0,
            "conflict_encoder_acc": conflict_encoder_acc,
            "conflict_llm_acc": conflict_llm_acc,
            "conflict_selected_acc": evaluation["conflict_metrics"]["accuracy"],
            "conflict_oracle_acc": conflict_oracle_acc,
        }
        table_rows.append(row)
        if write_all_samples:
            sample_indices = np.arange(n_samples)
        elif write_called_samples:
            sample_indices = np.flatnonzero(called)
        else:
            sample_indices = np.flatnonzero(selected)
        for idx in sample_indices:
            selected_pred = int(evaluation["pred"][idx])
            sample_rows.append(
                {
                    "dataset": target_name,
                    "sample_id": arrays["sample_ids"][idx],
                    "call_gate_mode": call_gate_mode,
                    "call_scorer": call_scorer,
                    "call_budget": float(requested_call_budget),
                    "source_call_threshold": source_call_threshold,
                    "adoption_mode": adoption_mode,
                    "adoption_value": float(adoption_value),
                    "task_type_binary_threshold": task_type_binary_threshold,
                    "task_type_multi_threshold": task_type_multi_threshold,
                    "resolved_adoption_threshold": None
                    if resolved_adoption_threshold is None
                    else float(resolved_adoption_threshold),
                    "js_drift_cap": js_drift_cap,
                    "js_drift_cap_trigger": js_drift_cap_trigger,
                    "called_llm": bool(called[idx]),
                    "eligible_conflict_after_call": bool(called[idx] and conflict[idx]),
                    "selected_switch": bool(selected[idx]),
                    "call_score": float(call_score[idx]),
                    "coarse_source_gain": float(coarse_gain[idx]),
                    "coarse_source_precision": float(coarse_precision[idx]),
                    "source_gain": float(source_gain[idx]),
                    "source_precision": float(source_precision[idx]),
                    "selected_js_drift_vs_default": drift,
                    "y_true": int(arrays["y_true"][idx]),
                    "y_true_label": label_name(int(arrays["y_true"][idx]), target_data["class_names"]),
                    "encoder_pred": int(arrays["encoder_pred"][idx]),
                    "encoder_label": label_name(int(arrays["encoder_pred"][idx]), target_data["class_names"]),
                    "llm_pred": int(arrays["llm_pred"][idx]) if bool(arrays["llm_covered"][idx]) else None,
                    "llm_label": label_name(int(arrays["llm_pred"][idx]), target_data["class_names"])
                    if bool(arrays["llm_covered"][idx])
                    else None,
                    "selected_pred": selected_pred,
                    "selected_label": label_name(selected_pred, target_data["class_names"]),
                    "selected_probs": json.dumps(
                        [float(value) for value in selected_probs[idx].tolist()],
                        ensure_ascii=True,
                        separators=(",", ":"),
                    ),
                    "selected_correct": bool(selected_pred == int(arrays["y_true"][idx])),
                }
            )

    for scorer in call_scorers:
        scores, eligible = call_scores(arrays, scorer, coarse_gain, coarse_precision)
        source_scores, source_eligible = source_call_score_distribution(source_data, scorer, calibration)
        for call_gate_mode in call_gate_modes:
            for budget in call_budgets:
                budget_n = int(math.ceil(float(n_samples) * float(budget))) if budget > 0 else 0
                if call_gate_mode == "topk":
                    called = select_top_k(scores, eligible, budget_n)
                    source_call_threshold = None
                    source_threshold_source_n = None
                    source_threshold_called_n = None
                    source_threshold_called_rate = None
                elif call_gate_mode == "source_threshold":
                    (
                        source_call_threshold,
                        source_threshold_source_n,
                        source_threshold_called_n,
                        source_threshold_called_rate,
                    ) = source_threshold_for_budget(source_scores, source_eligible, budget)
                    if source_call_threshold is None:
                        called = np.zeros(scores.shape[0], dtype=bool)
                    else:
                        called = eligible & (scores >= float(source_call_threshold))
                else:
                    raise ValueError(f"Unsupported call gate mode: {call_gate_mode}")

                called_conflict = called & conflict
                if include_adoption_ablations:
                    append_policy(
                        call_gate_mode,
                        scorer,
                        scores,
                        eligible,
                        budget,
                        budget_n,
                        source_call_threshold,
                        source_threshold_source_n,
                        source_threshold_called_n,
                        source_threshold_called_rate,
                        called,
                        called_conflict,
                        "called_conflict",
                        0.0,
                        None,
                    )
                    uncertainty_threshold = threshold_for_fraction(
                        source_uncertainty_scores,
                        source_uncertainty_conflicts,
                        budget,
                    )
                    if uncertainty_threshold is None:
                        uncertainty_selected = np.zeros(scores.shape[0], dtype=bool)
                    else:
                        uncertainty_selected = called_conflict & (
                            encoder_uncertainty(arrays) >= float(uncertainty_threshold)
                        )
                    append_policy(
                        call_gate_mode,
                        scorer,
                        scores,
                        eligible,
                        budget,
                        budget_n,
                        source_call_threshold,
                        source_threshold_source_n,
                        source_threshold_called_n,
                        source_threshold_called_rate,
                        called,
                        uncertainty_selected,
                        "uncertainty_only_adoption",
                        budget,
                        uncertainty_threshold,
                    )
                    for cap in js_drift_caps:
                        guarded = streaming_js_guard_selection(
                            arrays,
                            default_expert,
                            uncertainty_selected,
                            encoder_uncertainty(arrays),
                            cap,
                            target_data["num_classes"],
                        )
                        append_policy(
                            call_gate_mode,
                            scorer,
                            scores,
                            eligible,
                            budget,
                            budget_n,
                            source_call_threshold,
                            source_threshold_source_n,
                            source_threshold_called_n,
                            source_threshold_called_rate,
                            called,
                            guarded,
                            "uncertainty_only_adoption_stream_js_guard",
                            budget,
                            uncertainty_threshold,
                            js_drift_cap=float(cap),
                            pre_cap_switch_n=int(uncertainty_selected.sum()),
                        )

                for threshold in precision_thresholds:
                    selected = called_conflict & (source_precision >= float(threshold)) & (source_gain > 0.0)
                    append_policy(
                        call_gate_mode,
                        scorer,
                        scores,
                        eligible,
                        budget,
                        budget_n,
                        source_call_threshold,
                        source_threshold_source_n,
                        source_threshold_called_n,
                        source_threshold_called_rate,
                        called,
                        selected,
                        "precision_threshold",
                        threshold,
                        threshold,
                    )
                    for cap in js_drift_caps:
                        capped = cap_selection_by_js_drift(
                            arrays,
                            default_expert,
                            selected,
                            source_precision,
                            cap,
                            target_data["num_classes"],
                        )
                        append_policy(
                            call_gate_mode,
                            scorer,
                            scores,
                            eligible,
                            budget,
                            budget_n,
                            source_call_threshold,
                            source_threshold_source_n,
                            source_threshold_called_n,
                            source_threshold_called_rate,
                            called,
                            capped,
                            "precision_threshold_js_cap",
                            threshold,
                            threshold,
                            js_drift_cap=float(cap),
                            pre_cap_switch_n=int(selected.sum()),
                        )
                        for trigger in js_drift_cap_triggers:
                            triggered_capped = triggered_js_cap_selection(
                                arrays,
                                default_expert,
                                selected,
                                source_precision,
                                cap,
                                trigger,
                                target_data["num_classes"],
                            )
                            append_policy(
                                call_gate_mode,
                                scorer,
                                scores,
                                eligible,
                                budget,
                                budget_n,
                                source_call_threshold,
                                source_threshold_source_n,
                                source_threshold_called_n,
                                source_threshold_called_rate,
                                called,
                                triggered_capped,
                                "precision_threshold_js_cap_triggered",
                                threshold,
                                threshold,
                                js_drift_cap=float(cap),
                                js_drift_cap_trigger=float(trigger),
                                pre_cap_switch_n=int(selected.sum()),
                            )

                for binary_threshold, multi_threshold in task_type_thresholds:
                    threshold = binary_threshold if target_data["num_classes"] == 2 else multi_threshold
                    adoption_value = float(binary_threshold) * 100.0 + float(multi_threshold)
                    selected = called_conflict & (source_precision >= float(threshold)) & (source_gain > 0.0)
                    append_policy(
                        call_gate_mode,
                        scorer,
                        scores,
                        eligible,
                        budget,
                        budget_n,
                        source_call_threshold,
                        source_threshold_source_n,
                        source_threshold_called_n,
                        source_threshold_called_rate,
                        called,
                        selected,
                        "task_type_precision_threshold",
                        adoption_value,
                        threshold,
                        task_type_binary_threshold=float(binary_threshold),
                        task_type_multi_threshold=float(multi_threshold),
                    )
                    for cap in js_drift_caps:
                        streaming_guarded = streaming_js_guard_selection(
                            arrays,
                            default_expert,
                            selected,
                            source_precision,
                            cap,
                            target_data["num_classes"],
                        )
                        append_policy(
                            call_gate_mode,
                            scorer,
                            scores,
                            eligible,
                            budget,
                            budget_n,
                            source_call_threshold,
                            source_threshold_source_n,
                            source_threshold_called_n,
                            source_threshold_called_rate,
                            called,
                            streaming_guarded,
                            "task_type_precision_threshold_stream_js_guard",
                            adoption_value,
                            threshold,
                            task_type_binary_threshold=float(binary_threshold),
                            task_type_multi_threshold=float(multi_threshold),
                            js_drift_cap=float(cap),
                            pre_cap_switch_n=int(selected.sum()),
                        )
                    for cap in js_drift_caps:
                        capped = cap_selection_by_js_drift(
                            arrays,
                            default_expert,
                            selected,
                            source_precision,
                            cap,
                            target_data["num_classes"],
                        )
                        append_policy(
                            call_gate_mode,
                            scorer,
                            scores,
                            eligible,
                            budget,
                            budget_n,
                            source_call_threshold,
                            source_threshold_source_n,
                            source_threshold_called_n,
                            source_threshold_called_rate,
                            called,
                            capped,
                            "task_type_precision_threshold_js_cap",
                            adoption_value,
                            threshold,
                            task_type_binary_threshold=float(binary_threshold),
                            task_type_multi_threshold=float(multi_threshold),
                            js_drift_cap=float(cap),
                            pre_cap_switch_n=int(selected.sum()),
                        )
                        for trigger in js_drift_cap_triggers:
                            triggered_capped = triggered_js_cap_selection(
                                arrays,
                                default_expert,
                                selected,
                                source_precision,
                                cap,
                                trigger,
                                target_data["num_classes"],
                            )
                            append_policy(
                                call_gate_mode,
                                scorer,
                                scores,
                                eligible,
                                budget,
                                budget_n,
                                source_call_threshold,
                                source_threshold_source_n,
                                source_threshold_called_n,
                                source_threshold_called_rate,
                                called,
                                triggered_capped,
                                "task_type_precision_threshold_js_cap_triggered",
                                adoption_value,
                                threshold,
                                task_type_binary_threshold=float(binary_threshold),
                                task_type_multi_threshold=float(multi_threshold),
                                js_drift_cap=float(cap),
                                js_drift_cap_trigger=float(trigger),
                                pre_cap_switch_n=int(selected.sum()),
                            )

    details = {
        "target_dataset": target_name,
        "target_domain": dataset_domain(target_name),
        "default_expert": default_expert,
        "source_datasets": list(source_data.keys()),
        "calibration": {
            key: value
            for key, value in calibration.items()
            if key not in {"scores", "rows"}
        },
        "coarse_key_counts": {str(key): int(value) for key, value in Counter(coarse_keys).items()},
        "target_coarse_gain_counts": {
            "positive": int((coarse_gain > 0.0).sum()),
            "zero": int((np.abs(coarse_gain) <= 1e-12).sum()),
            "negative": int((coarse_gain < 0.0).sum()),
        },
        "target_detailed_gain_counts_on_conflicts": {
            "positive": int((source_gain[conflict] > 0.0).sum()),
            "zero": int((np.abs(source_gain[conflict]) <= 1e-12).sum()),
            "negative": int((source_gain[conflict] < 0.0).sum()),
            "conflict_n": int(conflict.sum()),
        },
    }
    return table_rows, sample_rows, details


def summarize_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    skip = {
        "dataset",
        "target_domain",
        "source_datasets",
        "default_expert",
        "call_gate_mode",
        "call_scorer",
        "adoption_mode",
        "js_drift_cap",
        "js_drift_cap_trigger",
        "n",
        "call_budget_n",
        "call_eligible_n",
        "called_n",
        "called_conflict_n",
        "selected_switch_n",
        "conflict_n",
    }
    value_fields = [field for field in TABLE_FIELDS if field not in skip]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cap = row.get("js_drift_cap")
        cap_key = "none" if cap is None or cap == "" else f"{float(cap):.4f}"
        trigger = row.get("js_drift_cap_trigger")
        trigger_key = "none" if trigger is None or trigger == "" else f"{float(trigger):.4f}"
        key = "|".join(
            [
                str(row["call_gate_mode"]),
                str(row["call_scorer"]),
                f"{float(row['call_budget']):.4f}",
                str(row["adoption_mode"]),
                f"{float(row['adoption_value']):.4f}",
                cap_key,
                trigger_key,
            ]
        )
        groups[key].append(row)
    by_policy = {}
    for key, policy_rows in sorted(groups.items()):
        by_policy[key] = {
            "n_datasets": len(policy_rows),
            "n_total": int(sum(int(row["n"]) for row in policy_rows)),
            "unweighted_mean": {
                field: mean_or_none([row.get(field) for row in policy_rows])
                for field in value_fields
            },
            "weighted_by_samples": {
                field: weighted_mean_or_none(policy_rows, field, "n")
                for field in value_fields
            },
            "weighted_by_conflicts": {
                "conflict_encoder_acc": weighted_mean_or_none(policy_rows, "conflict_encoder_acc", "conflict_n"),
                "conflict_llm_acc": weighted_mean_or_none(policy_rows, "conflict_llm_acc", "conflict_n"),
                "conflict_selected_acc": weighted_mean_or_none(policy_rows, "conflict_selected_acc", "conflict_n"),
                "conflict_oracle_acc": weighted_mean_or_none(policy_rows, "conflict_oracle_acc", "conflict_n"),
            },
        }
    return {
        "n_rows": len(rows),
        "by_policy": by_policy,
    }


def write_grouped_best_effort(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def main() -> int:
    args = parse_args()
    datasets = split_csv(args.datasets)
    call_gate_modes = split_csv(args.call_gate_modes)
    call_scorers = split_csv(args.call_scorers)
    call_budgets = parse_float_csv(args.call_budgets)
    precision_thresholds = parse_float_csv(args.precision_thresholds)
    task_type_thresholds = parse_threshold_pair_csv(args.task_type_thresholds)
    js_drift_caps = parse_float_csv(args.js_drift_caps)
    js_drift_cap_triggers = parse_float_csv(args.js_drift_cap_triggers)
    for mode in call_gate_modes:
        if mode not in {"topk", "source_threshold"}:
            raise ValueError(f"Unsupported call gate mode {mode!r}")
    for scorer in call_scorers:
        if scorer not in {"uncertainty", "coarse_gain_x_uncertainty", "coarse_precision_x_uncertainty"}:
            raise ValueError(f"Unsupported call scorer {scorer!r}")
    for budget in call_budgets:
        if budget < 0.0 or budget > 1.0:
            raise ValueError(f"Call budget must be in [0, 1], got {budget}")

    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    prepared: dict[str, dict[str, Any]] = {}
    for dataset in datasets:
        if dataset not in DATASET_RUN_DIRS:
            raise ValueError(f"Unsupported dataset {dataset!r}. Known: {sorted(DATASET_RUN_DIRS)}")
        dataset_run_dir = Path(args.runs_root) / DATASET_RUN_DIRS[dataset]
        prepared[dataset] = prepare_dataset(dataset, dataset_run_dir, args.timecap_data_root, args.device)

    table_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    by_dataset: dict[str, Any] = {}
    for target in datasets:
        source_names = source_names_for_target(target, datasets, args.source_group_mode)
        source_data = {name: prepared[name] for name in source_names}
        rows, samples, details = analyze_dataset(
            target,
            prepared[target],
            source_data,
            call_gate_modes,
            call_scorers,
            call_budgets,
            precision_thresholds,
            task_type_thresholds,
            js_drift_caps,
            js_drift_cap_triggers,
            args.n_bins,
            args.min_bucket_n,
            args.smoothing,
            args.write_called_samples,
            args.write_all_samples,
            args.include_adoption_ablations,
        )
        table_rows.extend(rows)
        sample_rows.extend(samples)
        by_dataset[target] = details
        print(
            json.dumps(
                {
                    "dataset": target,
                    "source_datasets": source_names,
                    "rows": len(rows),
                },
                ensure_ascii=True,
                sort_keys=True,
            ),
            flush=True,
        )

    summary = {
        "method": "ttca_sparse_llm_call_gate_diagnostic",
        "deployable_with_respect_to_target_labels": True,
        "uses_target_test_labels_for_router_training_or_selection": False,
        "uses_target_test_labels_for_evaluation": True,
        "uses_source_test_labels_for_calibration": True,
        "uses_transductive_target_call_ranking": "topk" in call_gate_modes,
        "supports_streaming_target_call_decisions": "source_threshold" in call_gate_modes,
        "notes": [
            "This run freezes both the static-base encoder and released in-context LLM predictions.",
            "The first-stage call score does not use target LLM labels or target labels.",
            "topk call_gate_mode is a transductive replay diagnostic because it ranks the full target split.",
            "source_threshold call_gate_mode calibrates a fixed score threshold on source datasets and applies it sample-by-sample on target.",
            "Source-domain calibration uses source datasets' released test labels because released in-context LLM coverage is test-only.",
            "The second-stage adoption score is evaluated only for simulated called samples.",
            "Because released LLM predictions already cover the test split, this is still a replay diagnostic of sparse LLM calling, not a fresh API run.",
            "Target labels are used only after fixed call budgets and adoption thresholds have produced predictions.",
        ],
        "run_dir": str(run_dir),
        "datasets": datasets,
        "domain_groups": DOMAIN_GROUPS,
        "device": args.device,
        "timecap_data_root": args.timecap_data_root,
        "source_group_mode": args.source_group_mode,
        "default_expert": "encoder",
        "call_gate_modes": call_gate_modes,
        "call_scorers": call_scorers,
        "call_budgets": call_budgets,
        "precision_thresholds": precision_thresholds,
        "task_type_thresholds": [
            {"binary": float(binary), "multi": float(multi)}
            for binary, multi in task_type_thresholds
        ],
        "js_drift_caps": js_drift_caps,
        "js_drift_cap_triggers": js_drift_cap_triggers,
        "n_bins": args.n_bins,
        "min_bucket_n": args.min_bucket_n,
        "smoothing": args.smoothing,
        "by_dataset": by_dataset,
        "dataset_average": summarize_table(table_rows),
    }

    write_json(run_dir / "summary.json", summary)
    write_csv(run_dir / "call_gate_table.csv", table_rows, TABLE_FIELDS)
    write_text(run_dir / "call_gate_table.md", markdown_table(table_rows, TABLE_FIELDS))
    write_grouped_best_effort(run_dir / "samples.csv", sample_rows, SAMPLE_FIELDS)
    write_jsonl(run_dir / "samples.jsonl", sample_rows)
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
