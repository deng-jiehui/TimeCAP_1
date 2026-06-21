from __future__ import annotations

import argparse
import csv
import json
import sys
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

from run_collaboration_router_oracle import (  # noqa: E402
    as_numpy,
    choose_oracle_predictions,
    core_table_rows,
    markdown_table,
    mean_or_none,
    metrics_for,
    summarize_dataset_average,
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
    collect_static_base_bundle,
    label_name,
)


DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_fnspid_structured"
    / "collaboration_router_gate"
)

ROUTER_TABLE_FIELDS = [
    "dataset",
    "n",
    "tune_best_single_source",
    "test_best_single_f1",
    "oracle_f1",
    "oracle_gap_f1",
    "selected_router",
    "selected_f1",
    "selected_delta_vs_tune_best_f1",
    "selected_delta_vs_test_best_single_f1",
    "selected_oracle_capture_f1",
    "selected_acc",
    "selected_switch_rate",
    "selected_conflict_switch_rate",
    "selected_correct_switches",
    "selected_harmful_switches",
    "best_non_single_router",
    "best_non_single_f1",
    "best_non_single_oracle_capture_f1",
    "conflict_n",
    "conflict_ratio",
    "conflict_encoder_acc",
    "conflict_llm_acc",
    "conflict_selected_acc",
    "conflict_oracle_acc",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train lightweight non-LLM collaboration routers on the tune split "
            "and evaluate frozen encoder/LLM routing on the test split."
        )
    )
    parser.add_argument(
        "--datasets",
        default="finance_sp500,finance_nikkei,weather_ny,weather_sf,weather_hs,healthcare_positive,healthcare_mortality",
    )
    parser.add_argument("--runs_root", default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default="tune_gate_7ds_static_base_released_incontext")
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threshold_grid_size", type=int, default=101)
    parser.add_argument(
        "--selection_metric",
        choices=["f1_macro", "accuracy"],
        default="f1_macro",
        help="Tune-split metric used to select thresholds and the final router.",
    )
    return parser.parse_args()


def safe_entropy(probs: np.ndarray) -> np.ndarray:
    if probs.shape[1] <= 1:
        return np.zeros(probs.shape[0], dtype=float)
    clipped = np.clip(probs, 1e-12, 1.0)
    return (-(clipped * np.log(clipped)).sum(axis=1) / np.log(probs.shape[1])).astype(float)


def probability_margin(probs: np.ndarray) -> np.ndarray:
    if probs.shape[1] <= 1:
        return np.ones(probs.shape[0], dtype=float)
    sorted_probs = np.sort(probs, axis=1)
    return (sorted_probs[:, -1] - sorted_probs[:, -2]).astype(float)


def one_hot(indices: np.ndarray, num_classes: int) -> np.ndarray:
    out = np.zeros((indices.shape[0], num_classes), dtype=float)
    valid = (indices >= 0) & (indices < num_classes)
    out[np.arange(indices.shape[0])[valid], indices[valid]] = 1.0
    return out


def split_arrays(bundle: dict[str, Any], split: str) -> dict[str, Any]:
    if split == "tune":
        outputs = bundle["tune_outputs"]
        base_probs = as_numpy(bundle["tune_base_probs"]).astype(float)
        base_pred = as_numpy(bundle["tune_base_pred"]).astype(int)
        base_confidence = as_numpy(bundle["tune_base_confidence"]).astype(float)
        base_entropy = as_numpy(bundle["tune_base_entropy"]).astype(float)
        llm_probs = as_numpy(bundle["tune_llm_probs"]).astype(float)
        llm_pred = as_numpy(bundle["tune_llm_pred"]).astype(int)
        llm_confidence = as_numpy(bundle["tune_llm_confidence"]).astype(float)
        llm_coverage = as_numpy(bundle["tune_llm_coverage"]).astype(float) > 0
    elif split == "test":
        outputs = bundle["outputs"]
        base_probs = as_numpy(bundle["base_probs"]).astype(float)
        base_pred = as_numpy(bundle["base_pred"]).astype(int)
        base_confidence = as_numpy(bundle["base_confidence"]).astype(float)
        base_entropy = as_numpy(bundle["base_entropy"]).astype(float)
        llm_probs = as_numpy(bundle["llm_probs"]).astype(float)
        llm_pred = as_numpy(bundle["llm_pred"]).astype(int)
        llm_confidence = as_numpy(bundle["llm_confidence"]).astype(float)
        llm_coverage = as_numpy(bundle["llm_coverage"]).astype(float) > 0
    else:
        raise ValueError(f"Unknown split: {split}")

    return {
        "split": split,
        "sample_ids": [str(item) for item in outputs["sample_ids"]],
        "y_true": as_numpy(outputs["labels"]).astype(int),
        "encoder_probs": base_probs,
        "encoder_pred": base_pred,
        "encoder_confidence": base_confidence,
        "encoder_entropy": base_entropy,
        "encoder_margin": probability_margin(base_probs),
        "llm_probs": llm_probs,
        "llm_pred": llm_pred,
        "llm_confidence": llm_confidence,
        "llm_entropy": safe_entropy(llm_probs),
        "llm_margin": probability_margin(llm_probs),
        "llm_covered": llm_coverage,
    }


def make_features(arrays: dict[str, Any], num_classes: int) -> tuple[np.ndarray, list[str]]:
    encoder_pred = arrays["encoder_pred"]
    llm_pred = arrays["llm_pred"]
    encoder_probs = arrays["encoder_probs"]
    llm_probs = arrays["llm_probs"]
    covered = arrays["llm_covered"].astype(float)
    agreement = (encoder_pred == llm_pred).astype(float)
    conflict = (encoder_pred != llm_pred).astype(float)

    scalar_features = [
        ("encoder_confidence", arrays["encoder_confidence"]),
        ("encoder_entropy", arrays["encoder_entropy"]),
        ("encoder_margin", arrays["encoder_margin"]),
        ("llm_confidence", arrays["llm_confidence"]),
        ("llm_entropy", arrays["llm_entropy"]),
        ("llm_margin", arrays["llm_margin"]),
        ("llm_minus_encoder_confidence", arrays["llm_confidence"] - arrays["encoder_confidence"]),
        ("llm_minus_encoder_margin", arrays["llm_margin"] - arrays["encoder_margin"]),
        ("agreement", agreement),
        ("conflict", conflict),
        ("llm_covered", covered),
    ]
    feature_parts = [np.asarray(values, dtype=float).reshape(-1, 1) for _name, values in scalar_features]
    feature_names = [name for name, _values in scalar_features]

    for prefix, matrix in [
        ("encoder_prob", encoder_probs),
        ("llm_prob", llm_probs),
        ("llm_minus_encoder_prob", llm_probs - encoder_probs),
        ("encoder_pred", one_hot(encoder_pred, num_classes)),
        ("llm_pred", one_hot(llm_pred, num_classes)),
    ]:
        feature_parts.append(matrix.astype(float))
        feature_names.extend(f"{prefix}_{idx}" for idx in range(matrix.shape[1]))

    return np.concatenate(feature_parts, axis=1), feature_names


def oracle_action_target(arrays: dict[str, Any]) -> np.ndarray:
    y_true = arrays["y_true"]
    encoder_correct = arrays["encoder_pred"] == y_true
    llm_correct = arrays["llm_pred"] == y_true
    return (arrays["llm_covered"] & llm_correct & ~encoder_correct).astype(int)


def select_best_threshold(
    scores: np.ndarray,
    arrays: dict[str, Any],
    num_classes: int,
    thresholds: np.ndarray,
    selection_metric: str,
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    for threshold in thresholds:
        pred, use_llm = predictions_from_scores(scores, arrays, float(threshold))
        metrics = metrics_for(arrays["y_true"], pred, num_classes)
        candidate = {
            "threshold": float(threshold),
            "metrics": metrics,
            "switch_n": int(use_llm.sum()),
            "switch_rate": float(use_llm.mean()) if use_llm.size else 0.0,
        }
        if best is None:
            best = candidate
            continue
        metric = candidate["metrics"][selection_metric]
        best_metric = best["metrics"][selection_metric]
        if metric is None:
            continue
        if best_metric is None or metric > best_metric + 1e-12:
            best = candidate
        elif abs(metric - best_metric) <= 1e-12:
            # Conservative tie-break: keep the same tune score with fewer switches.
            if candidate["switch_n"] < best["switch_n"]:
                best = candidate
            elif candidate["switch_n"] == best["switch_n"] and candidate["threshold"] > best["threshold"]:
                best = candidate
    if best is None:
        raise RuntimeError("Threshold selection failed.")
    return best


def predictions_from_scores(scores: np.ndarray, arrays: dict[str, Any], threshold: float) -> tuple[np.ndarray, np.ndarray]:
    use_llm = (
        (scores >= threshold)
        & arrays["llm_covered"]
        & (arrays["encoder_pred"] != arrays["llm_pred"])
    )
    pred = arrays["encoder_pred"].copy()
    pred[use_llm] = arrays["llm_pred"][use_llm]
    return pred, use_llm


def constant_scores(value: float, size: int) -> np.ndarray:
    return np.full(size, float(value), dtype=float)


def fit_logreg_scores(
    train_x: np.ndarray,
    train_y: np.ndarray,
    score_x: np.ndarray,
    train_mask: np.ndarray,
    class_weight: str | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    mask = train_mask.astype(bool)
    y = train_y[mask]
    info: dict[str, Any] = {
        "train_n": int(mask.sum()),
        "positive_n": int(y.sum()) if y.size else 0,
        "class_weight": class_weight,
        "constant": None,
    }
    if y.size == 0:
        info["constant"] = 0.0
        return constant_scores(0.0, score_x.shape[0]), info
    unique = np.unique(y)
    if unique.size < 2:
        value = float(unique[0])
        info["constant"] = value
        return constant_scores(value, score_x.shape[0]), info

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight=class_weight,
            max_iter=1000,
            solver="liblinear",
            random_state=2026,
        ),
    )
    model.fit(train_x[mask], y)
    info["constant"] = None
    return model.predict_proba(score_x)[:, 1].astype(float), info


def candidate_scores(
    tune_arrays: dict[str, Any],
    test_arrays: dict[str, Any],
    tune_x: np.ndarray,
    test_x: np.ndarray,
    threshold_grid_size: int,
) -> list[dict[str, Any]]:
    tune_target = oracle_action_target(tune_arrays)
    all_mask = np.ones(tune_target.shape[0], dtype=bool)
    conflict_mask = tune_arrays["llm_covered"] & (tune_arrays["encoder_pred"] != tune_arrays["llm_pred"])
    probability_thresholds = np.linspace(0.0, 1.0, threshold_grid_size)
    signed_thresholds = np.linspace(-1.0, 1.0, threshold_grid_size)

    candidates = [
        {
            "name": "encoder_only",
            "kind": "single",
            "tune_scores": constant_scores(0.0, tune_target.shape[0]),
            "test_scores": constant_scores(0.0, test_arrays["y_true"].shape[0]),
            "thresholds": np.asarray([1.0]),
            "fit_info": {},
        },
        {
            "name": "llm_only",
            "kind": "single",
            "tune_scores": constant_scores(1.0, tune_target.shape[0]),
            "test_scores": constant_scores(1.0, test_arrays["y_true"].shape[0]),
            "thresholds": np.asarray([0.0]),
            "fit_info": {},
        },
        {
            "name": "confidence_delta_gate",
            "kind": "threshold",
            "tune_scores": tune_arrays["llm_confidence"] - tune_arrays["encoder_confidence"],
            "test_scores": test_arrays["llm_confidence"] - test_arrays["encoder_confidence"],
            "thresholds": signed_thresholds,
            "fit_info": {},
        },
        {
            "name": "margin_delta_gate",
            "kind": "threshold",
            "tune_scores": tune_arrays["llm_margin"] - tune_arrays["encoder_margin"],
            "test_scores": test_arrays["llm_margin"] - test_arrays["encoder_margin"],
            "thresholds": signed_thresholds,
            "fit_info": {},
        },
        {
            "name": "encoder_entropy_gate",
            "kind": "threshold",
            "tune_scores": tune_arrays["encoder_entropy"],
            "test_scores": test_arrays["encoder_entropy"],
            "thresholds": probability_thresholds,
            "fit_info": {},
        },
    ]

    for train_name, mask in [("all", all_mask), ("conflict", conflict_mask)]:
        for class_weight in [None, "balanced"]:
            suffix = "plain" if class_weight is None else "balanced"
            tune_scores, fit_info = fit_logreg_scores(tune_x, tune_target, tune_x, mask, class_weight)
            test_scores, _test_info = fit_logreg_scores(tune_x, tune_target, test_x, mask, class_weight)
            candidates.append(
                {
                    "name": f"logreg_{train_name}_{suffix}",
                    "kind": "logreg",
                    "tune_scores": tune_scores,
                    "test_scores": test_scores,
                    "thresholds": probability_thresholds,
                    "fit_info": fit_info,
                }
            )
    return candidates


def evaluate_predictions(
    y_true: np.ndarray,
    pred: np.ndarray,
    use_llm: np.ndarray,
    arrays: dict[str, Any],
    num_classes: int,
) -> dict[str, Any]:
    metrics = metrics_for(y_true, pred, num_classes)
    conflict = arrays["llm_covered"] & (arrays["encoder_pred"] != arrays["llm_pred"])
    conflict_metrics = metrics_for(y_true[conflict], pred[conflict], num_classes)
    encoder_correct = arrays["encoder_pred"] == y_true
    llm_correct = arrays["llm_pred"] == y_true
    correct_switch = use_llm & llm_correct & ~encoder_correct
    harmful_switch = use_llm & ~llm_correct & encoder_correct
    both_wrong_switch = use_llm & ~llm_correct & ~encoder_correct
    return {
        "metrics": metrics,
        "conflict_metrics": conflict_metrics,
        "switch_n": int(use_llm.sum()),
        "switch_rate": float(use_llm.mean()) if use_llm.size else 0.0,
        "conflict_switch_rate": float(use_llm[conflict].mean()) if int(conflict.sum()) else 0.0,
        "correct_switches": int(correct_switch.sum()),
        "harmful_switches": int(harmful_switch.sum()),
        "both_wrong_switches": int(both_wrong_switch.sum()),
    }


def oracle_capture(value: float | None, baseline: float | None, oracle: float | None) -> float | None:
    if value is None or baseline is None or oracle is None:
        return None
    denom = oracle - baseline
    if denom <= 1e-12:
        return None
    return float((value - baseline) / denom)


def choose_candidate(candidates: list[dict[str, Any]], selection_metric: str) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    for candidate in candidates:
        metric = candidate["tune_selection"]["metrics"][selection_metric]
        if best is None:
            best = candidate
            continue
        best_metric = best["tune_selection"]["metrics"][selection_metric]
        if metric > best_metric + 1e-12:
            best = candidate
        elif abs(metric - best_metric) <= 1e-12:
            if candidate["tune_selection"]["switch_n"] < best["tune_selection"]["switch_n"]:
                best = candidate
    if best is None:
        raise RuntimeError("Candidate selection failed.")
    return best


def candidate_result(
    candidate: dict[str, Any],
    tune_arrays: dict[str, Any],
    test_arrays: dict[str, Any],
    num_classes: int,
    selection_metric: str,
) -> dict[str, Any]:
    tune_selection = select_best_threshold(
        candidate["tune_scores"],
        tune_arrays,
        num_classes,
        candidate["thresholds"],
        selection_metric,
    )
    test_pred, test_use_llm = predictions_from_scores(
        candidate["test_scores"],
        test_arrays,
        tune_selection["threshold"],
    )
    test_eval = evaluate_predictions(
        test_arrays["y_true"],
        test_pred,
        test_use_llm,
        test_arrays,
        num_classes,
    )
    return {
        "name": candidate["name"],
        "kind": candidate["kind"],
        "fit_info": candidate["fit_info"],
        "tune_selection": tune_selection,
        "test": test_eval,
    }


def single_expert_metrics(arrays: dict[str, Any], num_classes: int) -> dict[str, Any]:
    llm_fallback = arrays["encoder_pred"].copy()
    llm_fallback[arrays["llm_covered"]] = arrays["llm_pred"][arrays["llm_covered"]]
    return {
        "encoder": metrics_for(arrays["y_true"], arrays["encoder_pred"], num_classes),
        "llm": metrics_for(arrays["y_true"], llm_fallback, num_classes),
    }


def tune_best_single_source(tune_arrays: dict[str, Any], num_classes: int, selection_metric: str) -> str:
    metrics = single_expert_metrics(tune_arrays, num_classes)
    encoder_metric = metrics["encoder"][selection_metric]
    llm_metric = metrics["llm"][selection_metric]
    if llm_metric > encoder_metric + 1e-12:
        return "llm"
    return "encoder"


def analyze_dataset(
    dataset: str,
    run_dir: Path,
    timecap_data_root: str,
    device: str,
    selection_metric: str,
    threshold_grid_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bundle = collect_static_base_bundle(dataset, run_dir, timecap_data_root, device)
    class_names = tuple(bundle["class_names"])
    num_classes = len(class_names)
    tune_arrays = split_arrays(bundle, "tune")
    test_arrays = split_arrays(bundle, "test")
    tune_x, feature_names = make_features(tune_arrays, num_classes)
    test_x, _ = make_features(test_arrays, num_classes)

    oracle_pred, oracle_sources = choose_oracle_predictions(
        test_arrays["y_true"],
        test_arrays["encoder_pred"],
        test_arrays["llm_pred"],
        test_arrays["llm_covered"],
    )
    test_single = single_expert_metrics(test_arrays, num_classes)
    tune_best_source = tune_best_single_source(tune_arrays, num_classes, selection_metric)
    tune_best_test_metrics = test_single[tune_best_source]
    test_best_single_f1 = max(test_single["encoder"]["f1_macro"], test_single["llm"]["f1_macro"])
    test_best_single_acc = max(test_single["encoder"]["accuracy"], test_single["llm"]["accuracy"])
    oracle_metrics = metrics_for(test_arrays["y_true"], oracle_pred, num_classes)

    raw_candidates = candidate_scores(tune_arrays, test_arrays, tune_x, test_x, threshold_grid_size)
    evaluated_candidates = [
        candidate_result(candidate, tune_arrays, test_arrays, num_classes, selection_metric)
        for candidate in raw_candidates
    ]
    selected = choose_candidate(evaluated_candidates, selection_metric)
    non_single_candidates = [item for item in evaluated_candidates if item["kind"] != "single"]
    best_non_single = choose_candidate(non_single_candidates, selection_metric)

    conflict = test_arrays["llm_covered"] & (test_arrays["encoder_pred"] != test_arrays["llm_pred"])
    selected_f1 = selected["test"]["metrics"]["f1_macro"]
    best_non_single_f1 = best_non_single["test"]["metrics"]["f1_macro"]
    selected_row = {
        "dataset": dataset,
        "n": int(test_arrays["y_true"].shape[0]),
        "tune_best_single_source": tune_best_source,
        "test_best_single_f1": test_best_single_f1,
        "oracle_f1": oracle_metrics["f1_macro"],
        "oracle_gap_f1": value_delta(oracle_metrics["f1_macro"], test_best_single_f1),
        "selected_router": selected["name"],
        "selected_f1": selected_f1,
        "selected_delta_vs_tune_best_f1": value_delta(selected_f1, tune_best_test_metrics["f1_macro"]),
        "selected_delta_vs_test_best_single_f1": value_delta(selected_f1, test_best_single_f1),
        "selected_oracle_capture_f1": oracle_capture(selected_f1, test_best_single_f1, oracle_metrics["f1_macro"]),
        "selected_acc": selected["test"]["metrics"]["accuracy"],
        "selected_switch_rate": selected["test"]["switch_rate"],
        "selected_conflict_switch_rate": selected["test"]["conflict_switch_rate"],
        "selected_correct_switches": selected["test"]["correct_switches"],
        "selected_harmful_switches": selected["test"]["harmful_switches"],
        "best_non_single_router": best_non_single["name"],
        "best_non_single_f1": best_non_single_f1,
        "best_non_single_oracle_capture_f1": oracle_capture(
            best_non_single_f1,
            test_best_single_f1,
            oracle_metrics["f1_macro"],
        ),
        "conflict_n": int(conflict.sum()),
        "conflict_ratio": float(conflict.mean()) if conflict.size else 0.0,
        "conflict_encoder_acc": metrics_for(
            test_arrays["y_true"][conflict],
            test_arrays["encoder_pred"][conflict],
            num_classes,
        )["accuracy"],
        "conflict_llm_acc": metrics_for(
            test_arrays["y_true"][conflict],
            test_arrays["llm_pred"][conflict],
            num_classes,
        )["accuracy"],
        "conflict_selected_acc": selected["test"]["conflict_metrics"]["accuracy"],
        "conflict_oracle_acc": metrics_for(test_arrays["y_true"][conflict], oracle_pred[conflict], num_classes)[
            "accuracy"
        ],
    }

    per_dataset = {
        "dataset": dataset,
        "class_names": list(class_names),
        "feature_names": feature_names,
        "n_tune": int(tune_arrays["y_true"].shape[0]),
        "n_test": int(test_arrays["y_true"].shape[0]),
        "selection_metric": selection_metric,
        "tune_best_single_source": tune_best_source,
        "single_experts": {
            "tune": single_expert_metrics(tune_arrays, num_classes),
            "test": test_single,
            "tune_best_source_test_metrics": tune_best_test_metrics,
            "test_best_single_f1_macro": float(test_best_single_f1),
            "test_best_single_accuracy": float(test_best_single_acc),
        },
        "oracle": {
            "metrics": oracle_metrics,
            "source_counts": {str(key): int(value) for key, value in dict(__import__("collections").Counter(oracle_sources)).items()},
        },
        "selected": selected,
        "best_non_single": best_non_single,
        "candidates": evaluated_candidates,
        "table_row": selected_row,
    }

    sample_rows = []
    raw_by_name = {candidate["name"]: candidate for candidate in raw_candidates}
    selected_scores = raw_by_name[selected["name"]]["test_scores"]
    selected_pred, selected_use_llm = predictions_from_scores(
        selected_scores,
        test_arrays,
        selected["tune_selection"]["threshold"],
    )
    for idx, sample_id in enumerate(test_arrays["sample_ids"]):
        sample_rows.append(
            {
                "dataset": dataset,
                "sample_id": sample_id,
                "y_true": int(test_arrays["y_true"][idx]),
                "y_true_label": label_name(int(test_arrays["y_true"][idx]), class_names),
                "encoder_pred": int(test_arrays["encoder_pred"][idx]),
                "encoder_label": label_name(int(test_arrays["encoder_pred"][idx]), class_names),
                "llm_pred": int(test_arrays["llm_pred"][idx]) if bool(test_arrays["llm_covered"][idx]) else None,
                "llm_label": label_name(int(test_arrays["llm_pred"][idx]), class_names)
                if bool(test_arrays["llm_covered"][idx])
                else None,
                "llm_covered": bool(test_arrays["llm_covered"][idx]),
                "conflict": bool(conflict[idx]),
                "selected_router": selected["name"],
                "selected_use_llm": bool(selected_use_llm[idx]),
                "selected_pred": int(selected_pred[idx]),
                "selected_label": label_name(int(selected_pred[idx]), class_names),
                "selected_correct": bool(int(selected_pred[idx]) == int(test_arrays["y_true"][idx])),
                "oracle_source": oracle_sources[idx],
                "oracle_pred": int(oracle_pred[idx]),
                "oracle_label": label_name(int(oracle_pred[idx]), class_names),
            }
        )
    return per_dataset, sample_rows


def router_dataset_average(rows: list[dict[str, Any]]) -> dict[str, Any]:
    value_fields = [field for field in ROUTER_TABLE_FIELDS if field not in {"dataset", "tune_best_single_source", "selected_router", "best_non_single_router", "n", "conflict_n"}]
    return {
        "n_datasets": len(rows),
        "n_total": int(sum(int(row["n"]) for row in rows)),
        "unweighted_mean": {
            field: mean_or_none([row.get(field) for row in rows])
            for field in value_fields
        },
        "weighted_by_samples": {
            field: weighted_mean_or_none(rows, field, "n")
            for field in value_fields
        },
        "weighted_by_conflicts": {
            "conflict_encoder_acc": weighted_mean_or_none(rows, "conflict_encoder_acc", "conflict_n"),
            "conflict_llm_acc": weighted_mean_or_none(rows, "conflict_llm_acc", "conflict_n"),
            "conflict_selected_acc": weighted_mean_or_none(rows, "conflict_selected_acc", "conflict_n"),
            "conflict_oracle_acc": weighted_mean_or_none(rows, "conflict_oracle_acc", "conflict_n"),
        },
    }


def main() -> int:
    args = parse_args()
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    by_dataset: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    oracle_like_by_dataset: dict[str, Any] = {}

    for dataset in datasets:
        if dataset not in DATASET_RUN_DIRS:
            raise ValueError(f"Unsupported dataset {dataset!r}. Known: {sorted(DATASET_RUN_DIRS)}")
        dataset_run_dir = Path(args.runs_root) / DATASET_RUN_DIRS[dataset]
        result, sample_rows = analyze_dataset(
            dataset,
            dataset_run_dir,
            args.timecap_data_root,
            args.device,
            args.selection_metric,
            args.threshold_grid_size,
        )
        by_dataset[dataset] = result
        all_rows.extend(sample_rows)
        table_rows.append(result["table_row"])

        # Compatibility table for oracle-style averages.
        oracle_like_by_dataset[dataset] = {
            "dataset": dataset,
            "n_total": result["n_test"],
            "covered": {
                "encoder": result["single_experts"]["test"]["encoder"],
                "llm": result["single_experts"]["test"]["llm"],
                "oracle": result["oracle"]["metrics"],
                "best_single_accuracy": result["single_experts"]["test_best_single_accuracy"],
                "best_single_f1_macro": result["single_experts"]["test_best_single_f1_macro"],
                "oracle_gain_over_best_single_accuracy": value_delta(
                    result["oracle"]["metrics"]["accuracy"],
                    result["single_experts"]["test_best_single_accuracy"],
                ),
                "oracle_gain_over_best_single_f1_macro": value_delta(
                    result["oracle"]["metrics"]["f1_macro"],
                    result["single_experts"]["test_best_single_f1_macro"],
                ),
            },
            "agreement_subset": {"shared_prediction": {"accuracy": None}},
            "conflict_subset": {
                "encoder": {"accuracy": result["table_row"]["conflict_encoder_acc"]},
                "llm": {"accuracy": result["table_row"]["conflict_llm_acc"]},
                "oracle": {"accuracy": result["table_row"]["conflict_oracle_acc"]},
            },
            "conflict_n": result["table_row"]["conflict_n"],
            "conflict_rate_among_covered": result["table_row"]["conflict_ratio"],
            "oracle_source_counts": result["oracle"]["source_counts"],
        }

        print(
            json.dumps(
                {
                    "dataset": dataset,
                    "tune_best_single": result["tune_best_single_source"],
                    "selected_router": result["selected"]["name"],
                    "selected_f1": result["table_row"]["selected_f1"],
                    "test_best_single_f1": result["table_row"]["test_best_single_f1"],
                    "oracle_f1": result["table_row"]["oracle_f1"],
                    "capture": result["table_row"]["selected_oracle_capture_f1"],
                    "switch_rate": result["table_row"]["selected_switch_rate"],
                },
                ensure_ascii=True,
                sort_keys=True,
            ),
            flush=True,
        )

    summary = {
        "method": "tune_trained_non_llm_collaboration_router",
        "deployable": True,
        "uses_test_labels_for_router_training_or_selection": False,
        "uses_tune_labels_for_router_training_and_selection": True,
        "notes": [
            "Routers are trained and threshold-selected on the tune split only, then evaluated on test.",
            "The oracle remains diagnostic and uses test labels only for upper-bound measurement.",
            "The selected_router is chosen by tune-split performance among single-expert and non-single candidates.",
        ],
        "run_dir": str(run_dir),
        "datasets": datasets,
        "device": args.device,
        "selection_metric": args.selection_metric,
        "threshold_grid_size": args.threshold_grid_size,
        "timecap_data_root": args.timecap_data_root,
        "by_dataset": by_dataset,
        "table": table_rows,
        "dataset_average": router_dataset_average(table_rows),
        "oracle_dataset_average": summarize_dataset_average(core_table_rows(oracle_like_by_dataset, datasets)),
    }
    write_json(run_dir / "summary.json", summary)
    write_jsonl(run_dir / "samples.jsonl", all_rows)
    write_csv(run_dir / "router_table.csv", table_rows, ROUTER_TABLE_FIELDS)
    write_text(run_dir / "router_table.md", markdown_table(table_rows, ROUTER_TABLE_FIELDS))
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
