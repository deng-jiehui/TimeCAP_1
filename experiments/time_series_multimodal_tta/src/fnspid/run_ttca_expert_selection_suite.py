from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FNSPID_ROOT = Path(__file__).resolve().parent
SRC_ROOT = FNSPID_ROOT.parent
if str(FNSPID_ROOT) not in sys.path:
    sys.path.insert(0, str(FNSPID_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from run_collaboration_router_lodo_gate import (  # noqa: E402
    DOMAIN_GROUPS,
    class_agnostic_features,
    dataset_domain,
    fit_logreg,
    model_scores,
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
from run_ttca_sparse_call_gate import (  # noqa: E402
    call_scores,
    coarse_source_scores_no_target_llm,
    source_call_score_distribution,
    source_threshold_for_budget,
)
from run_ttca_sparse_gate import (  # noqa: E402
    build_source_calibration,
    cap_selection_by_js_drift,
    encoder_uncertainty,
    lookup_calibration_scores,
    selected_js_drift,
)


DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_fnspid_structured"
    / "ttca_expert_selection_suite"
)

DATASET_FIELDS = [
    "dataset",
    "method",
    "deployable",
    "uses_target_labels_for_adaptation",
    "selection_family",
    "budget",
    "threshold",
    "js_drift_cap",
    "n",
    "encoder_f1",
    "llm_f1",
    "best_single_f1",
    "selected_f1",
    "oracle_f1",
    "delta_vs_best_single_f1",
    "oracle_gap_f1",
    "oracle_capture_f1",
    "selected_acc",
    "call_rate",
    "switch_rate",
    "conflict_switch_rate",
    "js_drift",
    "correct_switches",
    "harmful_switches",
    "neutral_switches",
    "conflict_n",
    "conflict_ratio",
    "conflict_encoder_acc",
    "conflict_llm_acc",
    "conflict_selected_acc",
    "conflict_oracle_acc",
]

SUMMARY_FIELDS = [
    "method",
    "deployable",
    "uses_target_labels_for_adaptation",
    "selection_family",
    "budget",
    "threshold",
    "js_drift_cap",
    "n_datasets",
    "n_total",
    "F1",
    "delta_vs_best_single",
    "oracle_capture",
    "accuracy",
    "call_rate",
    "switch_rate",
    "conflict_switch_rate",
    "js_drift",
    "correct_switches",
    "harmful_switches",
]

GAP_FIELDS = [
    "dataset",
    "method",
    "missed_llm_only_correct",
    "captured_llm_only_correct",
    "harmful_encoder_only_switches",
    "neutral_switches",
    "both_wrong_switches",
    "encoder_only_correct_total",
    "llm_only_correct_total",
    "both_correct_total",
    "both_wrong_total",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a zero-new-API TTCA expert-selection suite inspired by selective "
            "prediction, learning-to-defer, cascades, calibration, and online expert advice."
        )
    )
    parser.add_argument(
        "--datasets",
        default="finance_sp500,finance_nikkei,weather_ny,weather_sf,weather_hs,healthcare_positive,healthcare_mortality",
    )
    parser.add_argument("--runs_root", default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default="ttca_expert_selection_suite_7ds_static_base_released_incontext")
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--source_group_mode", choices=["all", "domain"], default="domain")
    parser.add_argument("--budgets", default="0.20,0.25,0.30,0.50,1.00")
    parser.add_argument("--router_threshold_grid_size", type=int, default=101)
    parser.add_argument("--n_bins", type=int, default=3)
    parser.add_argument("--min_bucket_n", type=int, default=5)
    parser.add_argument("--smoothing", type=float, default=2.0)
    parser.add_argument("--js_drift_caps", default="0.005,0.010,0.020,0.030")
    parser.add_argument("--online_eta", type=float, default=0.5)
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def conflict_mask(arrays: dict[str, Any]) -> np.ndarray:
    return arrays["llm_covered"] & (arrays["encoder_pred"] != arrays["llm_pred"])


def oracle_capture(value: float | None, baseline: float | None, oracle: float | None) -> float | None:
    if value is None or baseline is None or oracle is None:
        return None
    denom = oracle - baseline
    if denom <= 1e-12:
        return None
    return float((value - baseline) / denom)


def source_prediction(arrays: dict[str, Any], expert: str) -> np.ndarray:
    if expert == "encoder":
        return arrays["encoder_pred"].copy()
    if expert == "llm":
        pred = arrays["encoder_pred"].copy()
        covered = arrays["llm_covered"]
        pred[covered] = arrays["llm_pred"][covered]
        return pred
    raise ValueError(f"Unknown expert: {expert}")


def evaluate_selected(
    target_name: str,
    data: dict[str, Any],
    method: str,
    selection_family: str,
    selected: np.ndarray,
    called: np.ndarray | None,
    budget: float | None,
    threshold: float | None,
    js_drift_cap: float | None,
    deployable: bool,
    uses_target_labels_for_adaptation: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    arrays = data["arrays"]
    y_true = arrays["y_true"]
    pred = arrays["encoder_pred"].copy()
    pred[selected] = arrays["llm_pred"][selected]
    conflict = conflict_mask(arrays)
    single = target_single_metrics(data)
    oracle_pred, _oracle_sources, oracle_metrics = target_oracle(data)
    selected_metrics = metrics_for(y_true, pred, data["num_classes"])
    selected_conflict_metrics = metrics_for(y_true[conflict], pred[conflict], data["num_classes"])
    encoder_correct = arrays["encoder_pred"] == y_true
    llm_correct = arrays["llm_pred"] == y_true
    correct_switches = int((selected & llm_correct & ~encoder_correct).sum())
    harmful_switches = int((selected & ~llm_correct & encoder_correct).sum())
    neutral_switches = int((selected & (llm_correct == encoder_correct)).sum())
    called_mask = called if called is not None else selected
    best_single = max(single["encoder"]["f1_macro"], single["llm"]["f1_macro"])
    encoder_f1 = single["encoder"]["f1_macro"]
    llm_f1 = single["llm"]["f1_macro"]
    row = {
        "dataset": target_name,
        "method": method,
        "deployable": deployable,
        "uses_target_labels_for_adaptation": uses_target_labels_for_adaptation,
        "selection_family": selection_family,
        "budget": budget,
        "threshold": threshold,
        "js_drift_cap": js_drift_cap,
        "n": int(y_true.shape[0]),
        "encoder_f1": encoder_f1,
        "llm_f1": llm_f1,
        "best_single_f1": best_single,
        "selected_f1": selected_metrics["f1_macro"],
        "oracle_f1": oracle_metrics["f1_macro"],
        "delta_vs_best_single_f1": value_delta(selected_metrics["f1_macro"], best_single),
        "oracle_gap_f1": value_delta(oracle_metrics["f1_macro"], best_single),
        "oracle_capture_f1": oracle_capture(selected_metrics["f1_macro"], best_single, oracle_metrics["f1_macro"]),
        "selected_acc": selected_metrics["accuracy"],
        "call_rate": float(called_mask.mean()) if called_mask.size else 0.0,
        "switch_rate": float(selected.mean()) if selected.size else 0.0,
        "conflict_switch_rate": float(selected[conflict].mean()) if int(conflict.sum()) else 0.0,
        "js_drift": selected_js_drift(arrays, "encoder", selected, data["num_classes"]),
        "correct_switches": correct_switches,
        "harmful_switches": harmful_switches,
        "neutral_switches": neutral_switches,
        "conflict_n": int(conflict.sum()),
        "conflict_ratio": float(conflict.mean()) if conflict.size else 0.0,
        "conflict_encoder_acc": metrics_for(
            y_true[conflict],
            arrays["encoder_pred"][conflict],
            data["num_classes"],
        )["accuracy"],
        "conflict_llm_acc": metrics_for(
            y_true[conflict],
            arrays["llm_pred"][conflict],
            data["num_classes"],
        )["accuracy"],
        "conflict_selected_acc": selected_conflict_metrics["accuracy"],
        "conflict_oracle_acc": metrics_for(y_true[conflict], oracle_pred[conflict], data["num_classes"])["accuracy"],
    }
    gap = gap_decomposition(target_name, method, arrays, selected)
    return row, gap


def gap_decomposition(
    target_name: str,
    method: str,
    arrays: dict[str, Any],
    selected: np.ndarray,
) -> dict[str, Any]:
    y_true = arrays["y_true"]
    covered = arrays["llm_covered"]
    encoder_correct = arrays["encoder_pred"] == y_true
    llm_correct = arrays["llm_pred"] == y_true
    llm_only = covered & llm_correct & ~encoder_correct
    encoder_only = covered & encoder_correct & ~llm_correct
    both_correct = covered & encoder_correct & llm_correct
    both_wrong = covered & ~encoder_correct & ~llm_correct
    return {
        "dataset": target_name,
        "method": method,
        "missed_llm_only_correct": int((llm_only & ~selected).sum()),
        "captured_llm_only_correct": int((llm_only & selected).sum()),
        "harmful_encoder_only_switches": int((encoder_only & selected).sum()),
        "neutral_switches": int(((both_correct | both_wrong) & selected).sum()),
        "both_wrong_switches": int((both_wrong & selected).sum()),
        "encoder_only_correct_total": int(encoder_only.sum()),
        "llm_only_correct_total": int(llm_only.sum()),
        "both_correct_total": int(both_correct.sum()),
        "both_wrong_total": int(both_wrong.sum()),
    }


def select_top_budget(scores: np.ndarray, eligible: np.ndarray, budget: float) -> np.ndarray:
    selected = np.zeros(scores.shape[0], dtype=bool)
    indices = np.flatnonzero(eligible)
    if indices.size == 0 or budget <= 0.0:
        return selected
    if budget >= 1.0:
        selected[indices] = True
        return selected
    budget_n = int(math.ceil(float(indices.shape[0]) * float(budget)))
    order = sorted(indices.tolist(), key=lambda idx: (-float(scores[idx]), int(idx)))
    selected[np.asarray(order[:budget_n], dtype=int)] = True
    return selected


def build_source_threshold_policy(
    target_name: str,
    target_data: dict[str, Any],
    source_data: dict[str, dict[str, Any]],
    budget: float,
    n_bins: int,
    min_bucket_n: int,
    smoothing: float,
    threshold_binary: float = 0.50,
    threshold_multi: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    calibration = build_source_calibration(
        target_name,
        source_data,
        "encoder",
        n_bins=n_bins,
        min_bucket_n=min_bucket_n,
        smoothing=smoothing,
    )
    source_gain, source_precision, _levels, _keys = lookup_calibration_scores(
        target_data["arrays"],
        "encoder",
        calibration,
    )
    coarse_gain, coarse_precision, _coarse_keys = coarse_source_scores_no_target_llm(
        target_data["arrays"],
        calibration,
    )
    target_scores, target_eligible = call_scores(
        target_data["arrays"],
        "uncertainty",
        coarse_gain,
        coarse_precision,
    )
    source_scores, source_eligible = source_call_score_distribution(source_data, "uncertainty", calibration)
    threshold, _source_n, _called_n, _called_rate = source_threshold_for_budget(
        source_scores,
        source_eligible,
        budget,
    )
    if threshold is None:
        called = np.zeros(target_scores.shape[0], dtype=bool)
    else:
        called = target_eligible & (target_scores >= float(threshold))
    adoption_threshold = threshold_binary if target_data["num_classes"] == 2 else threshold_multi
    selected = (
        called
        & conflict_mask(target_data["arrays"])
        & (source_precision >= float(adoption_threshold))
        & (source_gain > 0.0)
    )
    return selected, called, threshold


def encoder_only_features(arrays: dict[str, Any], num_classes: int) -> tuple[np.ndarray, list[str]]:
    feature_pairs = [
        ("encoder_confidence", arrays["encoder_confidence"]),
        ("encoder_entropy", arrays["encoder_entropy"]),
        ("encoder_margin", arrays["encoder_margin"]),
        ("num_classes", np.full_like(arrays["encoder_confidence"], float(num_classes))),
    ]
    return (
        np.concatenate([np.asarray(values, dtype=float).reshape(-1, 1) for _name, values in feature_pairs], axis=1),
        [name for name, _values in feature_pairs],
    )


def helpful_llm_target(arrays: dict[str, Any]) -> np.ndarray:
    y_true = arrays["y_true"]
    encoder_correct = arrays["encoder_pred"] == y_true
    llm_correct = arrays["llm_pred"] == y_true
    return (arrays["llm_covered"] & llm_correct & ~encoder_correct).astype(int)


def fit_encoder_call_gate(
    source_data: dict[str, dict[str, Any]],
    target_data: dict[str, Any],
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    xs = []
    ys = []
    for data in source_data.values():
        x, _names = encoder_only_features(data["arrays"], data["num_classes"])
        xs.append(x)
        ys.append(helpful_llm_target(data["arrays"]))
    train_x = np.concatenate(xs, axis=0) if xs else np.empty((0, 0), dtype=float)
    train_y = np.concatenate(ys, axis=0) if ys else np.empty((0,), dtype=int)
    info = {
        "train_n": int(train_y.shape[0]),
        "positive_n": int(train_y.sum()) if train_y.size else 0,
        "feature_set": "encoder_only",
    }
    if train_y.size == 0:
        model_info = (None, 0.0)
    elif np.unique(train_y).size < 2:
        model_info = (None, float(train_y[0]))
    else:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=2026, solver="liblinear", class_weight="balanced"),
        )
        model.fit(train_x, train_y)
        model_info = (model, None)
    source_scores = {}
    for name, data in source_data.items():
        x, _names = encoder_only_features(data["arrays"], data["num_classes"])
        source_scores[name] = predict_binary_probability(model_info, x)
    x_target, _names = encoder_only_features(target_data["arrays"], target_data["num_classes"])
    target_scores = predict_binary_probability(model_info, x_target)
    return source_scores, target_scores, info


def fit_correctness_calibrators(source_data: dict[str, dict[str, Any]]) -> tuple[Any, Any, dict[str, Any]]:
    xs = []
    encoder_y = []
    llm_y = []
    for data in source_data.values():
        arrays = data["arrays"]
        x, _names = class_agnostic_features(arrays, data["num_classes"])
        mask = conflict_mask(arrays)
        xs.append(x[mask])
        encoder_y.append((arrays["encoder_pred"][mask] == arrays["y_true"][mask]).astype(int))
        llm_y.append((arrays["llm_pred"][mask] == arrays["y_true"][mask]).astype(int))
    train_x = np.concatenate(xs, axis=0) if xs else np.empty((0, 0), dtype=float)
    enc_y = np.concatenate(encoder_y, axis=0) if encoder_y else np.empty((0,), dtype=int)
    llm_y_arr = np.concatenate(llm_y, axis=0) if llm_y else np.empty((0,), dtype=int)
    info = {"train_n": int(train_x.shape[0]), "encoder_positive_n": int(enc_y.sum()), "llm_positive_n": int(llm_y_arr.sum())}
    return fit_binary_probability_model(train_x, enc_y), fit_binary_probability_model(train_x, llm_y_arr), info


def fit_binary_probability_model(train_x: np.ndarray, train_y: np.ndarray) -> tuple[Any, float | None]:
    if train_y.size == 0:
        return None, 0.0
    unique = np.unique(train_y)
    if unique.size < 2:
        return None, float(unique[0])
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=2026, solver="liblinear", class_weight="balanced"),
    )
    model.fit(train_x, train_y)
    return model, None


def predict_binary_probability(model_info: tuple[Any, float | None], x: np.ndarray) -> np.ndarray:
    model, constant = model_info
    if model is None:
        return np.full(x.shape[0], float(constant or 0.0), dtype=float)
    return model.predict_proba(x)[:, 1].astype(float)


def choose_source_threshold(
    scores_by_source: dict[str, np.ndarray],
    source_data: dict[str, dict[str, Any]],
    thresholds: np.ndarray,
) -> tuple[float, float]:
    best_threshold = float(thresholds[-1])
    best_score = float("-inf")
    best_switches = math.inf
    for threshold in thresholds:
        metric_values = []
        switches = 0
        for source_name, data in source_data.items():
            arrays = data["arrays"]
            selected = (scores_by_source[source_name] >= float(threshold)) & conflict_mask(arrays)
            pred = arrays["encoder_pred"].copy()
            pred[selected] = arrays["llm_pred"][selected]
            metric = metrics_for(arrays["y_true"], pred, data["num_classes"])["f1_macro"]
            metric_values.append(metric)
            switches += int(selected.sum())
        score = mean_or_none(metric_values)
        if score is None:
            continue
        if score > best_score + 1e-12 or (abs(score - best_score) <= 1e-12 and switches < best_switches):
            best_score = float(score)
            best_threshold = float(threshold)
            best_switches = switches
    return best_threshold, best_score


def train_logreg_defer_scores(
    source_data: dict[str, dict[str, Any]],
    target_data: dict[str, Any],
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    model, info = fit_logreg(source_data, class_weight="balanced")
    source_scores = {
        name: model_scores(model, info, data["features"])
        for name, data in source_data.items()
    }
    target_scores = model_scores(model, info, target_data["features"])
    return source_scores, target_scores, info


def train_correctness_margin_scores(
    source_data: dict[str, dict[str, Any]],
    target_data: dict[str, Any],
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    enc_model, llm_model, info = fit_correctness_calibrators(source_data)
    source_scores = {}
    for name, data in source_data.items():
        x, _names = class_agnostic_features(data["arrays"], data["num_classes"])
        source_scores[name] = predict_binary_probability(llm_model, x) - predict_binary_probability(enc_model, x)
    x_target, _names = class_agnostic_features(target_data["arrays"], target_data["num_classes"])
    target_scores = predict_binary_probability(llm_model, x_target) - predict_binary_probability(enc_model, x_target)
    return source_scores, target_scores, info


def online_weighted_majority(
    data: dict[str, Any],
    eta: float,
) -> np.ndarray:
    arrays = data["arrays"]
    selected = np.zeros(arrays["y_true"].shape[0], dtype=bool)
    weights = np.array([1.0, 1.0], dtype=float)  # encoder, llm
    for idx in range(arrays["y_true"].shape[0]):
        if bool(arrays["llm_covered"][idx]) and int(arrays["encoder_pred"][idx]) != int(arrays["llm_pred"][idx]):
            selected[idx] = bool(weights[1] > weights[0])
        encoder_loss = 0.0 if int(arrays["encoder_pred"][idx]) == int(arrays["y_true"][idx]) else 1.0
        if bool(arrays["llm_covered"][idx]):
            llm_loss = 0.0 if int(arrays["llm_pred"][idx]) == int(arrays["y_true"][idx]) else 1.0
        else:
            llm_loss = encoder_loss
        weights[0] *= math.exp(-float(eta) * encoder_loss)
        weights[1] *= math.exp(-float(eta) * llm_loss)
        total = float(weights.sum())
        if total > 0.0:
            weights /= total
    return selected


def online_conflict_precision(data: dict[str, Any], threshold: float = 0.5, smoothing: float = 2.0) -> np.ndarray:
    arrays = data["arrays"]
    selected = np.zeros(arrays["y_true"].shape[0], dtype=bool)
    helpful = 0.0
    harmful = 0.0
    for idx in range(arrays["y_true"].shape[0]):
        is_conflict = bool(arrays["llm_covered"][idx]) and int(arrays["encoder_pred"][idx]) != int(arrays["llm_pred"][idx])
        precision = (helpful + smoothing) / (helpful + harmful + 2.0 * smoothing)
        if is_conflict and precision >= float(threshold):
            selected[idx] = True
        encoder_correct = int(arrays["encoder_pred"][idx]) == int(arrays["y_true"][idx])
        llm_correct = bool(arrays["llm_covered"][idx]) and int(arrays["llm_pred"][idx]) == int(arrays["y_true"][idx])
        if is_conflict and llm_correct and not encoder_correct:
            helpful += 1.0
        elif is_conflict and encoder_correct and not llm_correct:
            harmful += 1.0
    return selected


def summary_group_key(row: dict[str, Any]) -> str:
    method = str(row["method"])
    budget = "" if row.get("budget") in {None, ""} else f"{float(row['budget']):.4f}"
    cap = "" if row.get("js_drift_cap") in {None, ""} else f"{float(row['js_drift_cap']):.4f}"
    if method in {
        "risk_coverage_source_threshold",
        "budgeted_cascade_uncertainty",
        "budgeted_cascade_uncertainty_js_guard",
    }:
        variable_part = f"{budget}|{cap}"
    else:
        variable_part = "|"
    return "|".join(
        [
            method,
            str(row["deployable"]),
            str(row["uses_target_labels_for_adaptation"]),
            str(row["selection_family"]),
            variable_part,
        ]
    )


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[summary_group_key(row)].append(row)
    summaries = []
    for _key, group in sorted(groups.items()):
        first = group[0]
        summaries.append(
            {
                "method": first["method"],
                "deployable": first["deployable"],
                "uses_target_labels_for_adaptation": first["uses_target_labels_for_adaptation"],
                "selection_family": first["selection_family"],
                "budget": first.get("budget"),
                "threshold": None,
                "js_drift_cap": first.get("js_drift_cap"),
                "n_datasets": len(group),
                "n_total": int(sum(int(row["n"]) for row in group)),
                "F1": mean_or_none([row["selected_f1"] for row in group]),
                "delta_vs_best_single": mean_or_none([row["delta_vs_best_single_f1"] for row in group]),
                "oracle_capture": mean_or_none([row["oracle_capture_f1"] for row in group if row["oracle_capture_f1"] is not None]),
                "accuracy": weighted_mean_or_none(group, "selected_acc", "n"),
                "call_rate": weighted_mean_or_none(group, "call_rate", "n"),
                "switch_rate": weighted_mean_or_none(group, "switch_rate", "n"),
                "conflict_switch_rate": weighted_mean_or_none(group, "conflict_switch_rate", "conflict_n"),
                "js_drift": mean_or_none([row["js_drift"] for row in group]),
                "correct_switches": mean_or_none([row["correct_switches"] for row in group]),
                "harmful_switches": mean_or_none([row["harmful_switches"] for row in group]),
            }
        )
    return summaries


def add_baselines(
    target: str,
    data: dict[str, Any],
    rows: list[dict[str, Any]],
    gaps: list[dict[str, Any]],
) -> None:
    arrays = data["arrays"]
    n = arrays["y_true"].shape[0]
    none = np.zeros(n, dtype=bool)
    all_conflict = conflict_mask(arrays)
    for method, selected, call_rate in [
        ("encoder_only", none, none),
        ("llm_on_conflict", all_conflict, all_conflict),
    ]:
        row, gap = evaluate_selected(
            target,
            data,
            method,
            "baseline",
            selected,
            call_rate,
            None,
            None,
            None,
            True,
            False,
        )
        rows.append(row)
        gaps.append(gap)
    oracle_pred, _sources, _metrics = target_oracle(data)
    oracle_selected = all_conflict & (oracle_pred == arrays["llm_pred"]) & (arrays["encoder_pred"] != arrays["llm_pred"])
    row, gap = evaluate_selected(
        target,
        data,
        "oracle_router",
        "oracle",
        oracle_selected,
        all_conflict,
        None,
        None,
        None,
        False,
        True,
    )
    rows.append(row)
    gaps.append(gap)


def main() -> int:
    args = parse_args()
    datasets = split_csv(args.datasets)
    budgets = parse_float_csv(args.budgets)
    js_caps = parse_float_csv(args.js_drift_caps)
    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    prepared: dict[str, dict[str, Any]] = {}
    for dataset in datasets:
        if dataset not in DATASET_RUN_DIRS:
            raise ValueError(f"Unsupported dataset {dataset!r}. Known: {sorted(DATASET_RUN_DIRS)}")
        dataset_run_dir = Path(args.runs_root) / DATASET_RUN_DIRS[dataset]
        prepared[dataset] = prepare_dataset(dataset, dataset_run_dir, args.timecap_data_root, args.device)

    rows: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    probability_thresholds = np.linspace(0.0, 1.0, args.router_threshold_grid_size)
    signed_thresholds = np.linspace(-1.0, 1.0, args.router_threshold_grid_size)

    for target in datasets:
        target_data = prepared[target]
        source_names = source_names_for_target(target, datasets, args.source_group_mode)
        source_data = {name: prepared[name] for name in source_names}
        if not source_data:
            raise ValueError(f"No source datasets for {target}; choose a wider source_group_mode.")
        add_baselines(target, target_data, rows, gaps)

        target_details: dict[str, Any] = {"source_datasets": source_names}

        for budget in budgets:
            selected, called, call_threshold = build_source_threshold_policy(
                target,
                target_data,
                source_data,
                budget,
                args.n_bins,
                args.min_bucket_n,
                args.smoothing,
            )
            row, gap = evaluate_selected(
                target,
                target_data,
                "risk_coverage_source_threshold",
                "selective_prediction",
                selected,
                called,
                budget,
                call_threshold,
                None,
                True,
                False,
            )
            rows.append(row)
            gaps.append(gap)

        source_scores, target_scores, defer_info = train_logreg_defer_scores(source_data, target_data)
        defer_threshold, defer_source_score = choose_source_threshold(source_scores, source_data, probability_thresholds)
        post_call_target_coverage = target_data["arrays"]["llm_covered"].copy()
        selected = (target_scores >= defer_threshold) & conflict_mask(target_data["arrays"])
        row, gap = evaluate_selected(
            target,
            target_data,
            "postcall_logreg_defer",
            "post_call_adoption",
            selected,
            post_call_target_coverage,
            None,
            defer_threshold,
            None,
            True,
            False,
        )
        rows.append(row)
        gaps.append(gap)
        target_details["postcall_logreg_defer"] = {
            "threshold": defer_threshold,
            "source_score": defer_source_score,
            "fit_info": defer_info,
        }

        source_scores, target_scores, calibration_info = train_correctness_margin_scores(source_data, target_data)
        calibration_threshold, calibration_source_score = choose_source_threshold(source_scores, source_data, signed_thresholds)
        selected = (target_scores >= calibration_threshold) & conflict_mask(target_data["arrays"])
        row, gap = evaluate_selected(
            target,
            target_data,
            "postcall_correctness_calibration_margin",
            "post_call_adoption",
            selected,
            post_call_target_coverage,
            None,
            calibration_threshold,
            None,
            True,
            False,
        )
        rows.append(row)
        gaps.append(gap)
        target_details["postcall_correctness_calibration_margin"] = {
            "threshold": calibration_threshold,
            "source_score": calibration_source_score,
            "fit_info": calibration_info,
        }

        source_scores, target_scores, call_gate_info = fit_encoder_call_gate(source_data, target_data)
        call_gate_threshold, call_gate_source_score = choose_source_threshold(source_scores, source_data, probability_thresholds)
        called = target_scores >= call_gate_threshold
        selected = called & conflict_mask(target_data["arrays"])
        row, gap = evaluate_selected(
            target,
            target_data,
            "encoder_only_logreg_call_gate",
            "learning_to_defer",
            selected,
            called,
            None,
            call_gate_threshold,
            None,
            True,
            False,
        )
        rows.append(row)
        gaps.append(gap)
        target_details["encoder_only_logreg_call_gate"] = {
            "threshold": call_gate_threshold,
            "source_score": call_gate_source_score,
            "fit_info": call_gate_info,
        }

        uncertainty = encoder_uncertainty(target_data["arrays"])
        for budget in budgets:
            selected = select_top_budget(uncertainty, conflict_mask(target_data["arrays"]), budget)
            row, gap = evaluate_selected(
                target,
                target_data,
                "budgeted_cascade_uncertainty",
                "dynamic_cascade",
                selected,
                selected,
                budget,
                None,
                None,
                False,
                False,
            )
            rows.append(row)
            gaps.append(gap)
            for cap in js_caps:
                capped = cap_selection_by_js_drift(
                    target_data["arrays"],
                    "encoder",
                    selected,
                    uncertainty,
                    cap,
                    target_data["num_classes"],
                )
                row, gap = evaluate_selected(
                    target,
                    target_data,
                    "budgeted_cascade_uncertainty_js_guard",
                    "dynamic_cascade",
                    capped,
                    selected,
                    budget,
                    None,
                    cap,
                    False,
                    False,
                )
                rows.append(row)
                gaps.append(gap)

        for method, selected in [
            ("online_weighted_majority", online_weighted_majority(target_data, args.online_eta)),
            ("online_conflict_precision", online_conflict_precision(target_data, threshold=0.5, smoothing=args.smoothing)),
        ]:
            row, gap = evaluate_selected(
                target,
                target_data,
                method,
                "online_expert_advice",
                selected,
                selected,
                None,
                None,
                None,
                False,
                True,
            )
            rows.append(row)
            gaps.append(gap)

        details[target] = target_details
        print(
            json.dumps(
                {
                    "dataset": target,
                    "source_datasets": source_names,
                    "rows_so_far": len(rows),
                },
                ensure_ascii=True,
                sort_keys=True,
            ),
            flush=True,
        )

    summary_rows = summarize_rows(rows)
    summary = {
        "method": "ttca_expert_selection_suite",
        "run_dir": str(run_dir),
        "datasets": datasets,
        "source_group_mode": args.source_group_mode,
        "domain_groups": DOMAIN_GROUPS,
        "device": args.device,
        "timecap_data_root": args.timecap_data_root,
        "budgets": budgets,
        "router_threshold_grid_size": args.router_threshold_grid_size,
        "js_drift_caps": js_caps,
        "online_eta": args.online_eta,
        "audit": {
            "uses_target_test_labels_for_evaluation": True,
            "risk_coverage_source_threshold_deployable": True,
            "encoder_only_logreg_call_gate_deployable": True,
            "postcall_logreg_defer_requires_llm_for_all_covered_samples": True,
            "postcall_correctness_calibration_requires_llm_for_all_covered_samples": True,
            "budgeted_cascade_uncertainty_deployable": False,
            "budgeted_cascade_uncertainty_uses_transductive_target_ranking": True,
            "online_expert_advice_uses_target_stream_labels_for_adaptation": True,
            "new_llm_api_calls": False,
            "uses_source_test_labels_for_calibration": True,
        },
        "details": details,
        "summary_rows": summary_rows,
    }
    write_json(run_dir / "summary.json", summary)
    write_csv(run_dir / "dataset_results.csv", rows, DATASET_FIELDS)
    write_text(run_dir / "dataset_results.md", markdown_table(rows, DATASET_FIELDS))
    write_csv(run_dir / "summary_table.csv", summary_rows, SUMMARY_FIELDS)
    write_text(run_dir / "summary_table.md", markdown_table(summary_rows, SUMMARY_FIELDS))
    write_csv(run_dir / "gap_decomposition.csv", gaps, GAP_FIELDS)
    write_text(run_dir / "gap_decomposition.md", markdown_table(gaps, GAP_FIELDS))
    write_jsonl(run_dir / "dataset_results.jsonl", rows)
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
