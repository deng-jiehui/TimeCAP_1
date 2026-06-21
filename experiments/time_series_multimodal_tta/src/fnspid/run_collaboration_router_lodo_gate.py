from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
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
    collect_static_base_bundle,
    label_name,
)


DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_fnspid_structured"
    / "collaboration_router_lodo_gate"
)

DOMAIN_GROUPS = {
    "finance": ("finance_sp500", "finance_nikkei"),
    "weather": ("weather_ny", "weather_sf", "weather_hs"),
    "healthcare": ("healthcare_positive", "healthcare_mortality"),
}

TABLE_FIELDS = [
    "dataset",
    "n",
    "source_datasets",
    "selected_router",
    "selected_threshold",
    "source_selection_score",
    "encoder_f1",
    "llm_f1",
    "best_single_f1",
    "selected_f1",
    "oracle_f1",
    "selected_delta_vs_best_single_f1",
    "oracle_gap_f1",
    "selected_oracle_capture_f1",
    "selected_acc",
    "selected_switch_rate",
    "selected_conflict_switch_rate",
    "selected_correct_switches",
    "selected_harmful_switches",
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
            "Leave-one-dataset-out diagnostic for a non-LLM collaboration router. "
            "The router is trained and threshold-selected on source datasets, then "
            "evaluated on a held-out target dataset."
        )
    )
    parser.add_argument(
        "--datasets",
        default="finance_sp500,finance_nikkei,weather_ny,weather_sf,weather_hs,healthcare_positive,healthcare_mortality",
    )
    parser.add_argument("--runs_root", default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default="lodo_gate_7ds_static_base_released_incontext")
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threshold_grid_size", type=int, default=101)
    parser.add_argument(
        "--source_group_mode",
        choices=["all", "domain"],
        default="all",
        help="Use all non-target datasets, or only datasets from the same coarse domain.",
    )
    parser.add_argument(
        "--selection_metric",
        choices=["f1_macro", "accuracy"],
        default="f1_macro",
        help="Source-dataset average metric used to select thresholds and router candidates.",
    )
    parser.add_argument(
        "--min_source_improvement",
        type=float,
        default=0.0,
        help=(
            "Require a non-single router to beat the best source-side single expert "
            "average by this margin; otherwise fall back to the best source-side single expert."
        ),
    )
    parser.add_argument(
        "--require_per_source_non_degradation",
        action="store_true",
        default=False,
        help=(
            "Only allow a non-single router if it is no worse than the best "
            "single expert on every source dataset."
        ),
    )
    return parser.parse_args()


def dataset_domain(dataset: str) -> str:
    for domain, members in DOMAIN_GROUPS.items():
        if dataset in members:
            return domain
    return "unknown"


def source_names_for_target(target_name: str, datasets: list[str], source_group_mode: str) -> list[str]:
    if source_group_mode == "all":
        return [name for name in datasets if name != target_name]
    if source_group_mode == "domain":
        target_domain = dataset_domain(target_name)
        return [name for name in datasets if name != target_name and dataset_domain(name) == target_domain]
    raise ValueError(f"Unsupported source_group_mode: {source_group_mode}")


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


def split_test_arrays(bundle: dict[str, Any]) -> dict[str, Any]:
    outputs = bundle["outputs"]
    encoder_probs = as_numpy(bundle["base_probs"]).astype(float)
    llm_probs = as_numpy(bundle["llm_probs"]).astype(float)
    return {
        "sample_ids": [str(item) for item in outputs["sample_ids"]],
        "y_true": as_numpy(outputs["labels"]).astype(int),
        "encoder_probs": encoder_probs,
        "encoder_pred": as_numpy(bundle["base_pred"]).astype(int),
        "encoder_confidence": as_numpy(bundle["base_confidence"]).astype(float),
        "encoder_entropy": as_numpy(bundle["base_entropy"]).astype(float),
        "encoder_margin": probability_margin(encoder_probs),
        "llm_probs": llm_probs,
        "llm_pred": as_numpy(bundle["llm_pred"]).astype(int),
        "llm_confidence": as_numpy(bundle["llm_confidence"]).astype(float),
        "llm_entropy": safe_entropy(llm_probs),
        "llm_margin": probability_margin(llm_probs),
        "llm_covered": as_numpy(bundle["llm_coverage"]).astype(float) > 0,
    }


def class_agnostic_features(arrays: dict[str, Any], num_classes: int) -> tuple[np.ndarray, list[str]]:
    agreement = (arrays["encoder_pred"] == arrays["llm_pred"]).astype(float)
    conflict = (arrays["encoder_pred"] != arrays["llm_pred"]).astype(float)
    llm_covered = arrays["llm_covered"].astype(float)
    feature_pairs = [
        ("encoder_confidence", arrays["encoder_confidence"]),
        ("encoder_entropy", arrays["encoder_entropy"]),
        ("encoder_margin", arrays["encoder_margin"]),
        ("llm_confidence", arrays["llm_confidence"]),
        ("llm_entropy", arrays["llm_entropy"]),
        ("llm_margin", arrays["llm_margin"]),
        ("llm_minus_encoder_confidence", arrays["llm_confidence"] - arrays["encoder_confidence"]),
        ("llm_minus_encoder_entropy", arrays["llm_entropy"] - arrays["encoder_entropy"]),
        ("llm_minus_encoder_margin", arrays["llm_margin"] - arrays["encoder_margin"]),
        ("agreement", agreement),
        ("conflict", conflict),
        ("llm_covered", llm_covered),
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


def conflict_mask(arrays: dict[str, Any]) -> np.ndarray:
    return arrays["llm_covered"] & (arrays["encoder_pred"] != arrays["llm_pred"])


def predictions_from_scores(scores: np.ndarray, arrays: dict[str, Any], threshold: float) -> tuple[np.ndarray, np.ndarray]:
    use_llm = (scores >= threshold) & conflict_mask(arrays)
    pred = arrays["encoder_pred"].copy()
    pred[use_llm] = arrays["llm_pred"][use_llm]
    return pred, use_llm


def constant_scores(value: float, size: int) -> np.ndarray:
    return np.full(size, float(value), dtype=float)


def single_expert_predictions(arrays: dict[str, Any], source: str) -> np.ndarray:
    if source == "encoder":
        return arrays["encoder_pred"].copy()
    if source == "llm":
        pred = arrays["encoder_pred"].copy()
        pred[arrays["llm_covered"]] = arrays["llm_pred"][arrays["llm_covered"]]
        return pred
    raise ValueError(f"Unknown source: {source}")


def evaluate_predictions(arrays: dict[str, Any], pred: np.ndarray, use_llm: np.ndarray, num_classes: int) -> dict[str, Any]:
    y_true = arrays["y_true"]
    conflict = conflict_mask(arrays)
    encoder_correct = arrays["encoder_pred"] == y_true
    llm_correct = arrays["llm_pred"] == y_true
    return {
        "metrics": metrics_for(y_true, pred, num_classes),
        "conflict_metrics": metrics_for(y_true[conflict], pred[conflict], num_classes),
        "switch_n": int(use_llm.sum()),
        "switch_rate": float(use_llm.mean()) if use_llm.size else 0.0,
        "conflict_switch_rate": float(use_llm[conflict].mean()) if int(conflict.sum()) else 0.0,
        "correct_switches": int((use_llm & llm_correct & ~encoder_correct).sum()),
        "harmful_switches": int((use_llm & ~llm_correct & encoder_correct).sum()),
        "both_wrong_switches": int((use_llm & ~llm_correct & ~encoder_correct).sum()),
    }


def oracle_capture(value: float | None, baseline: float | None, oracle: float | None) -> float | None:
    if value is None or baseline is None or oracle is None:
        return None
    denom = oracle - baseline
    if denom <= 1e-12:
        return None
    return float((value - baseline) / denom)


def fit_logreg(source_data: dict[str, dict[str, Any]], class_weight: str | None) -> tuple[Any, dict[str, Any]]:
    xs = []
    ys = []
    for data in source_data.values():
        mask = conflict_mask(data["arrays"])
        xs.append(data["features"][mask])
        ys.append(helpful_llm_target(data["arrays"])[mask])
    train_x = np.concatenate(xs, axis=0) if xs else np.empty((0, 0), dtype=float)
    train_y = np.concatenate(ys, axis=0) if ys else np.empty((0,), dtype=int)
    info = {
        "train_n": int(train_y.shape[0]),
        "positive_n": int(train_y.sum()) if train_y.size else 0,
        "class_weight": class_weight,
        "constant": None,
    }
    if train_y.size == 0:
        info["constant"] = 0.0
        return None, info
    unique = np.unique(train_y)
    if unique.size < 2:
        info["constant"] = float(unique[0])
        return None, info
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight=class_weight,
            max_iter=1000,
            random_state=2026,
            solver="liblinear",
        ),
    )
    model.fit(train_x, train_y)
    return model, info


def model_scores(model: Any, info: dict[str, Any], x: np.ndarray) -> np.ndarray:
    if model is None:
        return constant_scores(float(info.get("constant", 0.0) or 0.0), x.shape[0])
    return model.predict_proba(x)[:, 1].astype(float)


def build_candidates(
    source_data: dict[str, dict[str, Any]],
    target_data: dict[str, Any],
    threshold_grid_size: int,
) -> list[dict[str, Any]]:
    signed_thresholds = np.linspace(-1.0, 1.0, threshold_grid_size)
    probability_thresholds = np.linspace(0.0, 1.0, threshold_grid_size)

    def score_map(field: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
        source_scores = {name: data["scores"][field] for name, data in source_data.items()}
        return source_scores, target_data["scores"][field]

    candidates: list[dict[str, Any]] = []
    for name, value, thresholds in [
        ("encoder_only", 0.0, np.asarray([1.0])),
        ("llm_on_conflict", 1.0, np.asarray([0.0])),
    ]:
        candidates.append(
            {
                "name": name,
                "kind": "single" if name == "encoder_only" else "policy",
                "source_scores": {
                    source_name: constant_scores(value, data["arrays"]["y_true"].shape[0])
                    for source_name, data in source_data.items()
                },
                "target_scores": constant_scores(value, target_data["arrays"]["y_true"].shape[0]),
                "thresholds": thresholds,
                "fit_info": {},
            }
        )

    for name, field, thresholds in [
        ("confidence_delta_gate", "confidence_delta", signed_thresholds),
        ("margin_delta_gate", "margin_delta", signed_thresholds),
        ("entropy_delta_gate", "entropy_delta", signed_thresholds),
        ("encoder_entropy_gate", "encoder_entropy", probability_thresholds),
        ("llm_confidence_gate", "llm_confidence", probability_thresholds),
    ]:
        source_scores, target_scores = score_map(field)
        candidates.append(
            {
                "name": name,
                "kind": "threshold",
                "source_scores": source_scores,
                "target_scores": target_scores,
                "thresholds": thresholds,
                "fit_info": {},
            }
        )

    for class_weight in [None, "balanced"]:
        suffix = "plain" if class_weight is None else "balanced"
        model, info = fit_logreg(source_data, class_weight)
        candidates.append(
            {
                "name": f"logreg_lodo_{suffix}",
                "kind": "logreg",
                "source_scores": {
                    source_name: model_scores(model, info, data["features"])
                    for source_name, data in source_data.items()
                },
                "target_scores": model_scores(model, info, target_data["features"]),
                "thresholds": probability_thresholds,
                "fit_info": info,
            }
        )
    return candidates


def source_average_score(
    candidate: dict[str, Any],
    source_data: dict[str, dict[str, Any]],
    threshold: float,
    selection_metric: str,
) -> dict[str, Any]:
    metric_values = []
    switch_n = 0
    rows = {}
    for source_name, data in source_data.items():
        pred, use_llm = predictions_from_scores(candidate["source_scores"][source_name], data["arrays"], threshold)
        metrics = metrics_for(data["arrays"]["y_true"], pred, data["num_classes"])
        metric = metrics[selection_metric]
        metric_values.append(metric)
        switch_n += int(use_llm.sum())
        rows[source_name] = {
            "metrics": metrics,
            "switch_n": int(use_llm.sum()),
            "switch_rate": float(use_llm.mean()) if use_llm.size else 0.0,
        }
    return {
        "score": mean_or_none(metric_values),
        "switch_n": switch_n,
        "by_dataset": rows,
    }


def select_threshold(
    candidate: dict[str, Any],
    source_data: dict[str, dict[str, Any]],
    selection_metric: str,
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    for threshold in candidate["thresholds"]:
        result = source_average_score(candidate, source_data, float(threshold), selection_metric)
        current = {
            "threshold": float(threshold),
            "source_score": result["score"],
            "source_switch_n": result["switch_n"],
            "source_by_dataset": result["by_dataset"],
        }
        if best is None:
            best = current
            continue
        score = current["source_score"]
        best_score = best["source_score"]
        if score is None:
            continue
        if best_score is None or score > best_score + 1e-12:
            best = current
        elif abs(score - best_score) <= 1e-12:
            if current["source_switch_n"] < best["source_switch_n"]:
                best = current
            elif current["source_switch_n"] == best["source_switch_n"] and current["threshold"] > best["threshold"]:
                best = current
    if best is None:
        raise RuntimeError(f"Could not select threshold for {candidate['name']}")
    return best


def evaluate_candidate(
    candidate: dict[str, Any],
    source_data: dict[str, dict[str, Any]],
    target_data: dict[str, Any],
    selection_metric: str,
) -> dict[str, Any]:
    selected = select_threshold(candidate, source_data, selection_metric)
    pred, use_llm = predictions_from_scores(candidate["target_scores"], target_data["arrays"], selected["threshold"])
    target_eval = evaluate_predictions(target_data["arrays"], pred, use_llm, target_data["num_classes"])
    return {
        "name": candidate["name"],
        "kind": candidate["kind"],
        "fit_info": candidate["fit_info"],
        "threshold_selection": selected,
        "target": target_eval,
    }


def source_score(candidate: dict[str, Any]) -> float:
    value = candidate["threshold_selection"]["source_score"]
    if value is None:
        return float("-inf")
    return float(value)


def source_switch_n(candidate: dict[str, Any]) -> int:
    return int(candidate["threshold_selection"]["source_switch_n"])


def choose_best_by_source_score(evaluated: list[dict[str, Any]]) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    for candidate in evaluated:
        if best is None:
            best = candidate
            continue
        score = source_score(candidate)
        best_score = source_score(best)
        if score > best_score + 1e-12:
            best = candidate
        elif abs(score - best_score) <= 1e-12:
            if source_switch_n(candidate) < source_switch_n(best):
                best = candidate
    if best is None:
        raise RuntimeError("No candidate selected.")
    return best


def best_single_source_scores(single_candidates: list[dict[str, Any]], selection_metric: str) -> dict[str, float]:
    scores: dict[str, float] = {}
    for candidate in single_candidates:
        for dataset, row in candidate["threshold_selection"]["source_by_dataset"].items():
            metric = row["metrics"][selection_metric]
            if dataset not in scores or metric > scores[dataset]:
                scores[dataset] = float(metric)
    return scores


def non_degrading_on_sources(
    candidate: dict[str, Any],
    baseline_scores: dict[str, float],
    selection_metric: str,
) -> bool:
    for dataset, baseline in baseline_scores.items():
        row = candidate["threshold_selection"]["source_by_dataset"].get(dataset)
        if row is None:
            return False
        metric = row["metrics"][selection_metric]
        if metric + 1e-12 < baseline:
            return False
    return True


def choose_candidate(
    evaluated: list[dict[str, Any]],
    min_source_improvement: float,
    require_per_source_non_degradation: bool,
    selection_metric: str,
) -> dict[str, Any]:
    single_candidates = [
        candidate
        for candidate in evaluated
        if candidate["name"] in {"encoder_only", "llm_on_conflict"}
    ]
    if not single_candidates:
        raise RuntimeError("Expected encoder_only and llm_on_conflict single-expert candidates.")
    best_single = choose_best_by_source_score(single_candidates)
    best_single_score = source_score(best_single)
    per_source_baselines = best_single_source_scores(single_candidates, selection_metric)
    eligible = [
        candidate
        for candidate in evaluated
        if candidate["name"] in {"encoder_only", "llm_on_conflict"}
        or (
            source_score(candidate) >= best_single_score + min_source_improvement
            and (
                not require_per_source_non_degradation
                or non_degrading_on_sources(candidate, per_source_baselines, selection_metric)
            )
        )
    ]
    return choose_best_by_source_score(eligible)


def prepare_dataset(dataset: str, run_dir: Path, timecap_data_root: str, device: str) -> dict[str, Any]:
    bundle = collect_static_base_bundle(dataset, run_dir, timecap_data_root, device)
    class_names = tuple(bundle["class_names"])
    arrays = split_test_arrays(bundle)
    features, feature_names = class_agnostic_features(arrays, len(class_names))
    scores = {
        "confidence_delta": arrays["llm_confidence"] - arrays["encoder_confidence"],
        "margin_delta": arrays["llm_margin"] - arrays["encoder_margin"],
        "entropy_delta": arrays["encoder_entropy"] - arrays["llm_entropy"],
        "encoder_entropy": arrays["encoder_entropy"],
        "llm_confidence": arrays["llm_confidence"],
    }
    return {
        "dataset": dataset,
        "class_names": class_names,
        "num_classes": len(class_names),
        "arrays": arrays,
        "features": features,
        "feature_names": feature_names,
        "scores": scores,
    }


def target_oracle(data: dict[str, Any]) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    arrays = data["arrays"]
    oracle_pred, oracle_sources = choose_oracle_predictions(
        arrays["y_true"],
        arrays["encoder_pred"],
        arrays["llm_pred"],
        arrays["llm_covered"],
    )
    return oracle_pred, oracle_sources, metrics_for(arrays["y_true"], oracle_pred, data["num_classes"])


def target_single_metrics(data: dict[str, Any]) -> dict[str, Any]:
    arrays = data["arrays"]
    return {
        "encoder": metrics_for(arrays["y_true"], single_expert_predictions(arrays, "encoder"), data["num_classes"]),
        "llm": metrics_for(arrays["y_true"], single_expert_predictions(arrays, "llm"), data["num_classes"]),
    }


def analyze_heldout(
    target_name: str,
    prepared: dict[str, dict[str, Any]],
    source_names: list[str],
    threshold_grid_size: int,
    selection_metric: str,
    min_source_improvement: float,
    require_per_source_non_degradation: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    target_data = prepared[target_name]
    source_data = {name: prepared[name] for name in source_names}
    if not source_data:
        raise ValueError(f"No source datasets available for held-out target {target_name!r}.")
    candidates = build_candidates(source_data, target_data, threshold_grid_size)
    evaluated = [
        evaluate_candidate(candidate, source_data, target_data, selection_metric)
        for candidate in candidates
    ]
    selected = choose_candidate(
        evaluated,
        min_source_improvement,
        require_per_source_non_degradation,
        selection_metric,
    )
    non_single = [candidate for candidate in evaluated if candidate["kind"] != "single"]
    best_non_single = choose_best_by_source_score(non_single)

    arrays = target_data["arrays"]
    class_names = target_data["class_names"]
    num_classes = target_data["num_classes"]
    conflict = conflict_mask(arrays)
    single = target_single_metrics(target_data)
    best_single_f1 = max(single["encoder"]["f1_macro"], single["llm"]["f1_macro"])
    oracle_pred, oracle_sources, oracle_metrics = target_oracle(target_data)
    selected_f1 = selected["target"]["metrics"]["f1_macro"]
    source_names = ",".join(source_data.keys())

    row = {
        "dataset": target_name,
        "n": int(arrays["y_true"].shape[0]),
        "source_datasets": source_names,
        "selected_router": selected["name"],
        "selected_threshold": selected["threshold_selection"]["threshold"],
        "source_selection_score": selected["threshold_selection"]["source_score"],
        "encoder_f1": single["encoder"]["f1_macro"],
        "llm_f1": single["llm"]["f1_macro"],
        "best_single_f1": best_single_f1,
        "selected_f1": selected_f1,
        "oracle_f1": oracle_metrics["f1_macro"],
        "selected_delta_vs_best_single_f1": value_delta(selected_f1, best_single_f1),
        "oracle_gap_f1": value_delta(oracle_metrics["f1_macro"], best_single_f1),
        "selected_oracle_capture_f1": oracle_capture(selected_f1, best_single_f1, oracle_metrics["f1_macro"]),
        "selected_acc": selected["target"]["metrics"]["accuracy"],
        "selected_switch_rate": selected["target"]["switch_rate"],
        "selected_conflict_switch_rate": selected["target"]["conflict_switch_rate"],
        "selected_correct_switches": selected["target"]["correct_switches"],
        "selected_harmful_switches": selected["target"]["harmful_switches"],
        "conflict_n": int(conflict.sum()),
        "conflict_ratio": float(conflict.mean()) if conflict.size else 0.0,
        "conflict_encoder_acc": metrics_for(
            arrays["y_true"][conflict],
            arrays["encoder_pred"][conflict],
            num_classes,
        )["accuracy"],
        "conflict_llm_acc": metrics_for(
            arrays["y_true"][conflict],
            arrays["llm_pred"][conflict],
            num_classes,
        )["accuracy"],
        "conflict_selected_acc": selected["target"]["conflict_metrics"]["accuracy"],
        "conflict_oracle_acc": metrics_for(arrays["y_true"][conflict], oracle_pred[conflict], num_classes)["accuracy"],
    }

    raw_selected = next(candidate for candidate in candidates if candidate["name"] == selected["name"])
    selected_pred, selected_use_llm = predictions_from_scores(
        raw_selected["target_scores"],
        arrays,
        selected["threshold_selection"]["threshold"],
    )
    sample_rows = []
    for idx, sample_id in enumerate(arrays["sample_ids"]):
        sample_rows.append(
            {
                "dataset": target_name,
                "sample_id": sample_id,
                "y_true": int(arrays["y_true"][idx]),
                "y_true_label": label_name(int(arrays["y_true"][idx]), class_names),
                "encoder_pred": int(arrays["encoder_pred"][idx]),
                "encoder_label": label_name(int(arrays["encoder_pred"][idx]), class_names),
                "llm_pred": int(arrays["llm_pred"][idx]) if bool(arrays["llm_covered"][idx]) else None,
                "llm_label": label_name(int(arrays["llm_pred"][idx]), class_names)
                if bool(arrays["llm_covered"][idx])
                else None,
                "conflict": bool(conflict[idx]),
                "selected_router": selected["name"],
                "selected_use_llm": bool(selected_use_llm[idx]),
                "selected_pred": int(selected_pred[idx]),
                "selected_label": label_name(int(selected_pred[idx]), class_names),
                "selected_correct": bool(int(selected_pred[idx]) == int(arrays["y_true"][idx])),
                "oracle_source": oracle_sources[idx],
                "oracle_pred": int(oracle_pred[idx]),
                "oracle_label": label_name(int(oracle_pred[idx]), class_names),
            }
        )

    result = {
        "dataset": target_name,
        "target_domain": dataset_domain(target_name),
        "source_datasets": list(source_data.keys()),
        "selection_metric": selection_metric,
        "min_source_improvement": min_source_improvement,
        "require_per_source_non_degradation": require_per_source_non_degradation,
        "feature_names": target_data["feature_names"],
        "single_experts": single,
        "oracle": {
            "metrics": oracle_metrics,
            "source_counts": {str(key): int(value) for key, value in Counter(oracle_sources).items()},
        },
        "selected": selected,
        "best_non_single": best_non_single,
        "candidates": evaluated,
        "table_row": row,
    }
    return result, sample_rows


def summarize_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    skip = {"dataset", "source_datasets", "selected_router", "n", "conflict_n"}
    value_fields = [field for field in TABLE_FIELDS if field not in skip]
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

    prepared = {}
    for dataset in datasets:
        if dataset not in DATASET_RUN_DIRS:
            raise ValueError(f"Unsupported dataset {dataset!r}. Known: {sorted(DATASET_RUN_DIRS)}")
        dataset_run_dir = Path(args.runs_root) / DATASET_RUN_DIRS[dataset]
        prepared[dataset] = prepare_dataset(dataset, dataset_run_dir, args.timecap_data_root, args.device)

    by_dataset: dict[str, Any] = {}
    table_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for target in datasets:
        source_names = source_names_for_target(target, datasets, args.source_group_mode)
        result, rows = analyze_heldout(
            target,
            prepared,
            source_names,
            args.threshold_grid_size,
            args.selection_metric,
            args.min_source_improvement,
            args.require_per_source_non_degradation,
        )
        by_dataset[target] = result
        table_rows.append(result["table_row"])
        sample_rows.extend(rows)
        print(
            json.dumps(
                {
                    "dataset": target,
                    "selected_router": result["table_row"]["selected_router"],
                    "selected_f1": result["table_row"]["selected_f1"],
                    "best_single_f1": result["table_row"]["best_single_f1"],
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
        "method": "leave_one_dataset_out_non_llm_collaboration_router",
        "deployable_on_heldout_target_without_target_labels": True,
        "uses_target_test_labels_for_router_training_or_selection": False,
        "uses_source_dataset_labels_for_router_training_and_selection": True,
        "notes": [
            "Each target dataset is held out. Router models and thresholds are selected using only the other datasets.",
            "This is a cross-domain learnability diagnostic, not the final online TTCA protocol.",
            "All experts are frozen; the adapted object is only the collaboration decision policy.",
        ],
        "run_dir": str(run_dir),
        "datasets": datasets,
        "device": args.device,
        "selection_metric": args.selection_metric,
        "source_group_mode": args.source_group_mode,
        "min_source_improvement": args.min_source_improvement,
        "require_per_source_non_degradation": args.require_per_source_non_degradation,
        "threshold_grid_size": args.threshold_grid_size,
        "timecap_data_root": args.timecap_data_root,
        "by_dataset": by_dataset,
        "table": table_rows,
        "dataset_average": summarize_table(table_rows),
    }
    write_json(run_dir / "summary.json", summary)
    write_jsonl(run_dir / "samples.jsonl", sample_rows)
    write_csv(run_dir / "lodo_table.csv", table_rows, TABLE_FIELDS)
    write_text(run_dir / "lodo_table.md", markdown_table(table_rows, TABLE_FIELDS))
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
