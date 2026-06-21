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


DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_fnspid_structured"
    / "ttca_sparse_gate"
)

TABLE_FIELDS = [
    "dataset",
    "target_domain",
    "n",
    "source_datasets",
    "default_mode",
    "resolved_default",
    "alternate_expert",
    "scorer",
    "selection_mode",
    "selection_value",
    "js_drift_cap",
    "selected_js_drift_vs_default",
    "pre_cap_switch_n",
    "budget_conflict_fraction",
    "budget_conflict_n",
    "eligible_n",
    "selected_switch_n",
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
    "selected_switch_rate",
    "selected_conflict_switch_rate",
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

CALIBRATION_FIELDS = [
    "target_dataset",
    "source_datasets",
    "default_expert",
    "bucket_level",
    "bucket_key",
    "n",
    "helpful",
    "harmful",
    "both_correct",
    "both_wrong",
    "precision",
    "expected_gain",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a deployable-style TTCA sparse collaboration gate diagnostic. "
            "The gate freezes both experts, uses source-domain calibration plus "
            "target unlabeled scores, and evaluates fixed conflict budgets."
        )
    )
    parser.add_argument(
        "--datasets",
        default="finance_sp500,finance_nikkei,weather_ny,weather_sf,weather_hs,healthcare_positive,healthcare_mortality",
    )
    parser.add_argument("--runs_root", default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default="ttca_sparse_gate_7ds_static_base_released_incontext")
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--source_group_mode",
        choices=["all", "domain"],
        default="domain",
        help="Source datasets used for default expert prior and source calibration.",
    )
    parser.add_argument(
        "--default_modes",
        default="encoder,domain_prior",
        help=(
            "Comma-separated default expert modes. Supported: encoder,llm,domain_prior. "
            "domain_prior chooses the better source-side single expert before seeing target labels."
        ),
    )
    parser.add_argument(
        "--scorers",
        default="source_gain,source_gain_x_uncertainty,uncertainty",
        help="Comma-separated score functions. Supported: source_gain,source_gain_x_uncertainty,uncertainty.",
    )
    parser.add_argument(
        "--budgets",
        default="0,0.05,0.10,0.20",
        help="Comma-separated fractions of target conflict candidates allowed to switch.",
    )
    parser.add_argument(
        "--gain_thresholds",
        default="",
        help=(
            "Optional comma-separated source expected-gain thresholds. "
            "A threshold policy switches every conflict candidate whose source-calibrated expected gain is at least t."
        ),
    )
    parser.add_argument(
        "--precision_thresholds",
        default="",
        help=(
            "Optional comma-separated source precision thresholds. "
            "A threshold policy switches candidates whose source-calibrated precision is at least t and expected gain is positive."
        ),
    )
    parser.add_argument(
        "--js_drift_caps",
        default="",
        help=(
            "Optional comma-separated Jensen-Shannon drift caps. "
            "For each policy, additionally write a *_js_cap version that removes the lowest-scored switches "
            "until the selected prediction distribution is within this JS divergence from the default expert distribution."
        ),
    )
    parser.add_argument("--n_bins", type=int, default=3)
    parser.add_argument("--min_bucket_n", type=int, default=5)
    parser.add_argument("--smoothing", type=float, default=2.0)
    parser.add_argument(
        "--allow_negative_source_gain",
        action="store_true",
        default=False,
        help="Allow source-calibrated scorers to switch even when source expected gain is non-positive.",
    )
    parser.add_argument(
        "--write_all_samples",
        action="store_true",
        default=False,
        help="Write per-sample decisions for every policy row. By default only switched samples are written.",
    )
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def finite_quantile_edges(values: np.ndarray, n_bins: int) -> list[float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0 or n_bins <= 1:
        return []
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = np.quantile(finite, quantiles).tolist()
    deduped: list[float] = []
    for edge in edges:
        value = float(edge)
        if not deduped or abs(value - deduped[-1]) > 1e-12:
            deduped.append(value)
    return deduped


def bin_values(values: np.ndarray, edges: list[float]) -> np.ndarray:
    if not edges:
        return np.zeros(values.shape[0], dtype=int)
    return np.searchsorted(np.asarray(edges, dtype=float), values.astype(float), side="right").astype(int)


def encoder_uncertainty(arrays: dict[str, Any]) -> np.ndarray:
    entropy = np.clip(arrays["encoder_entropy"].astype(float), 0.0, 1.0)
    margin = np.clip(arrays["encoder_margin"].astype(float), 0.0, 1.0)
    confidence = np.clip(arrays["encoder_confidence"].astype(float), 0.0, 1.0)
    return ((entropy + (1.0 - margin) + (1.0 - confidence)) / 3.0).astype(float)


def encoder_reliability(arrays: dict[str, Any]) -> np.ndarray:
    entropy = np.clip(arrays["encoder_entropy"].astype(float), 0.0, 1.0)
    margin = np.clip(arrays["encoder_margin"].astype(float), 0.0, 1.0)
    confidence = np.clip(arrays["encoder_confidence"].astype(float), 0.0, 1.0)
    return (((1.0 - entropy) + margin + confidence) / 3.0).astype(float)


def conflict_mask(arrays: dict[str, Any]) -> np.ndarray:
    return arrays["llm_covered"] & (arrays["encoder_pred"] != arrays["llm_pred"])


def expert_predictions(arrays: dict[str, Any], expert: str) -> np.ndarray:
    if expert == "encoder":
        return arrays["encoder_pred"].copy()
    if expert == "llm":
        pred = arrays["encoder_pred"].copy()
        covered = arrays["llm_covered"]
        pred[covered] = arrays["llm_pred"][covered]
        return pred
    raise ValueError(f"Unsupported expert: {expert}")


def alternate_expert(default_expert: str) -> str:
    if default_expert == "encoder":
        return "llm"
    if default_expert == "llm":
        return "encoder"
    raise ValueError(f"Unsupported default expert: {default_expert}")


def candidate_mask(arrays: dict[str, Any], default_expert: str) -> np.ndarray:
    if default_expert not in {"encoder", "llm"}:
        raise ValueError(f"Unsupported default expert: {default_expert}")
    return conflict_mask(arrays)


def choose_domain_prior_default(source_data: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    if not source_data:
        return "encoder", {
            "source_encoder_f1": None,
            "source_llm_f1": None,
            "source_margin_f1": None,
            "fallback": "no_source_data",
        }
    encoder_f1s = []
    llm_f1s = []
    per_source = {}
    for source_name, data in source_data.items():
        single = target_single_metrics(data)
        encoder_f1 = single["encoder"]["f1_macro"]
        llm_f1 = single["llm"]["f1_macro"]
        encoder_f1s.append(encoder_f1)
        llm_f1s.append(llm_f1)
        per_source[source_name] = {
            "encoder_f1": encoder_f1,
            "llm_f1": llm_f1,
            "chosen": "llm" if llm_f1 > encoder_f1 + 1e-12 else "encoder",
        }
    source_encoder = mean_or_none(encoder_f1s)
    source_llm = mean_or_none(llm_f1s)
    if source_llm is not None and source_encoder is not None and source_llm > source_encoder + 1e-12:
        default_expert = "llm"
    else:
        default_expert = "encoder"
    return default_expert, {
        "source_encoder_f1": source_encoder,
        "source_llm_f1": source_llm,
        "source_margin_f1": value_delta(source_llm, source_encoder),
        "per_source": per_source,
    }


def source_outcome_counts(
    arrays: dict[str, Any],
    default_expert: str,
    mask: np.ndarray,
) -> dict[str, int]:
    default_pred = expert_predictions(arrays, default_expert)
    alt_pred = expert_predictions(arrays, alternate_expert(default_expert))
    y_true = arrays["y_true"]
    default_correct = default_pred == y_true
    alt_correct = alt_pred == y_true
    return {
        "n": int(mask.sum()),
        "helpful": int((mask & alt_correct & ~default_correct).sum()),
        "harmful": int((mask & ~alt_correct & default_correct).sum()),
        "both_correct": int((mask & alt_correct & default_correct).sum()),
        "both_wrong": int((mask & ~alt_correct & ~default_correct).sum()),
    }


def score_from_counts(counts: dict[str, int], smoothing: float) -> dict[str, float | int]:
    n = int(counts.get("n", 0))
    helpful = int(counts.get("helpful", 0))
    harmful = int(counts.get("harmful", 0))
    denom = float(n) + 2.0 * float(smoothing)
    precision = (float(helpful) + float(smoothing)) / denom if denom > 0 else 0.5
    expected_gain = (float(helpful) - float(harmful)) / denom if denom > 0 else 0.0
    return {
        "n": n,
        "helpful": helpful,
        "harmful": harmful,
        "both_correct": int(counts.get("both_correct", 0)),
        "both_wrong": int(counts.get("both_wrong", 0)),
        "precision": float(precision),
        "expected_gain": float(expected_gain),
    }


def merge_counts(rows: list[dict[str, int]]) -> dict[str, int]:
    merged = {"n": 0, "helpful": 0, "harmful": 0, "both_correct": 0, "both_wrong": 0}
    for row in rows:
        for key in merged:
            merged[key] += int(row.get(key, 0))
    return merged


def bucket_keys(
    arrays: dict[str, Any],
    default_expert: str,
    entropy_edges: list[float],
    margin_edges: list[float],
) -> dict[str, list[str]]:
    entropy_bins = bin_values(arrays["encoder_entropy"], entropy_edges)
    margin_bins = bin_values(arrays["encoder_margin"], margin_edges)
    default_pred = expert_predictions(arrays, default_expert)
    alt_pred = expert_predictions(arrays, alternate_expert(default_expert))
    coarse = [f"e={int(e)}|m={int(m)}" for e, m in zip(entropy_bins, margin_bins)]
    detailed = [
        f"e={int(e)}|m={int(m)}|pair={int(d)}>{int(a)}"
        for e, m, d, a in zip(entropy_bins, margin_bins, default_pred, alt_pred)
    ]
    return {
        "global": ["global" for _idx in range(default_pred.shape[0])],
        "coarse": coarse,
        "detailed": detailed,
    }


def build_source_calibration(
    target_name: str,
    source_data: dict[str, dict[str, Any]],
    default_expert: str,
    n_bins: int,
    min_bucket_n: int,
    smoothing: float,
) -> dict[str, Any]:
    source_entropy = []
    source_margin = []
    for data in source_data.values():
        source_entropy.append(data["arrays"]["encoder_entropy"])
        source_margin.append(data["arrays"]["encoder_margin"])
    entropy_values = np.concatenate(source_entropy, axis=0) if source_entropy else np.empty((0,), dtype=float)
    margin_values = np.concatenate(source_margin, axis=0) if source_margin else np.empty((0,), dtype=float)
    entropy_edges = finite_quantile_edges(entropy_values, n_bins)
    margin_edges = finite_quantile_edges(margin_values, n_bins)

    raw_counts: dict[str, dict[str, list[dict[str, int]]]] = {
        "global": defaultdict(list),
        "coarse": defaultdict(list),
        "detailed": defaultdict(list),
    }
    for source_name, data in source_data.items():
        arrays = data["arrays"]
        candidate = candidate_mask(arrays, default_expert)
        keys = bucket_keys(arrays, default_expert, entropy_edges, margin_edges)
        for idx in np.flatnonzero(candidate):
            single_mask = np.zeros(candidate.shape[0], dtype=bool)
            single_mask[idx] = True
            for level in ("global", "coarse", "detailed"):
                raw_counts[level][keys[level][idx]].append(source_outcome_counts(arrays, default_expert, single_mask))

    scored: dict[str, dict[str, dict[str, Any]]] = {"global": {}, "coarse": {}, "detailed": {}}
    rows = []
    source_names = ",".join(source_data.keys())
    for level, level_counts in raw_counts.items():
        for key, parts in sorted(level_counts.items()):
            merged = merge_counts(parts)
            scored_row = score_from_counts(merged, smoothing)
            scored[level][key] = scored_row
            rows.append(
                {
                    "target_dataset": target_name,
                    "source_datasets": source_names,
                    "default_expert": default_expert,
                    "bucket_level": level,
                    "bucket_key": key,
                    **scored_row,
                }
            )
    if "global" not in scored["global"]:
        empty = score_from_counts({"n": 0, "helpful": 0, "harmful": 0, "both_correct": 0, "both_wrong": 0}, smoothing)
        scored["global"]["global"] = empty
        rows.append(
            {
                "target_dataset": target_name,
                "source_datasets": source_names,
                "default_expert": default_expert,
                "bucket_level": "global",
                "bucket_key": "global",
                **empty,
            }
        )
    return {
        "target_dataset": target_name,
        "source_datasets": list(source_data.keys()),
        "default_expert": default_expert,
        "entropy_edges": entropy_edges,
        "margin_edges": margin_edges,
        "min_bucket_n": min_bucket_n,
        "smoothing": smoothing,
        "scores": scored,
        "rows": rows,
    }


def lookup_calibration_scores(
    arrays: dict[str, Any],
    default_expert: str,
    calibration: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    keys = bucket_keys(
        arrays,
        default_expert,
        calibration["entropy_edges"],
        calibration["margin_edges"],
    )
    gains = np.zeros(arrays["y_true"].shape[0], dtype=float)
    precisions = np.full(arrays["y_true"].shape[0], 0.5, dtype=float)
    used_levels: list[str] = []
    used_keys: list[str] = []
    score_tables = calibration["scores"]
    min_bucket_n = int(calibration["min_bucket_n"])
    for idx in range(arrays["y_true"].shape[0]):
        chosen_level = "global"
        chosen_key = "global"
        for level in ("detailed", "coarse"):
            key = keys[level][idx]
            row = score_tables.get(level, {}).get(key)
            if row is not None and int(row.get("n", 0)) >= min_bucket_n:
                chosen_level = level
                chosen_key = key
                break
        else:
            key = keys["global"][idx]
            row = score_tables.get("global", {}).get(key)
            if row is not None:
                chosen_level = "global"
                chosen_key = key
        row = score_tables[chosen_level][chosen_key]
        gains[idx] = float(row["expected_gain"])
        precisions[idx] = float(row["precision"])
        used_levels.append(chosen_level)
        used_keys.append(chosen_key)
    return gains, precisions, used_levels, used_keys


def score_candidates(
    arrays: dict[str, Any],
    default_expert: str,
    scorer: str,
    source_gain: np.ndarray,
) -> np.ndarray:
    if default_expert == "encoder":
        urgency = encoder_uncertainty(arrays)
    else:
        urgency = encoder_reliability(arrays)
    if scorer == "source_gain":
        return source_gain + 1e-3 * urgency
    if scorer == "source_gain_x_uncertainty":
        positive_gain = np.maximum(source_gain, 0.0)
        return positive_gain * (0.5 + 0.5 * urgency) + 1e-6 * urgency
    if scorer == "uncertainty":
        return urgency
    raise ValueError(f"Unsupported scorer: {scorer}")


def select_switches(
    scores: np.ndarray,
    candidates: np.ndarray,
    budget_fraction: float,
    source_gain: np.ndarray,
    conservative: bool,
) -> tuple[np.ndarray, int, int]:
    selected = np.zeros(scores.shape[0], dtype=bool)
    candidate_indices = np.flatnonzero(candidates)
    budget_n = int(math.ceil(float(candidate_indices.shape[0]) * float(budget_fraction))) if budget_fraction > 0 else 0
    if budget_n <= 0 or candidate_indices.shape[0] == 0:
        return selected, budget_n, 0
    eligible = candidate_indices
    if conservative:
        eligible = eligible[source_gain[eligible] > 0.0]
    if eligible.shape[0] == 0:
        return selected, budget_n, 0
    order = sorted(eligible.tolist(), key=lambda idx: (-float(scores[idx]), int(idx)))
    chosen = order[: min(budget_n, len(order))]
    selected[np.asarray(chosen, dtype=int)] = True
    return selected, budget_n, int(eligible.shape[0])


def select_by_gain_threshold(
    source_gain: np.ndarray,
    candidates: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, int, int]:
    selected = candidates & (source_gain >= float(threshold))
    return selected, int(selected.sum()), int(candidates.sum())


def select_by_precision_threshold(
    source_precision: np.ndarray,
    source_gain: np.ndarray,
    candidates: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, int, int]:
    selected = candidates & (source_precision >= float(threshold)) & (source_gain > 0.0)
    return selected, int(selected.sum()), int(candidates.sum())


def js_divergence_from_counts(left: np.ndarray, right: np.ndarray) -> float:
    left_total = float(left.sum())
    right_total = float(right.sum())
    if left_total <= 0 or right_total <= 0:
        return 0.0
    p = left.astype(float) / left_total
    q = right.astype(float) / right_total
    m = 0.5 * (p + q)
    value = 0.0
    for dist in (p, q):
        mask = (dist > 0.0) & (m > 0.0)
        value += 0.5 * float(np.sum(dist[mask] * np.log(dist[mask] / m[mask])))
    return value


def selected_prediction_distribution(
    arrays: dict[str, Any],
    default_expert: str,
    selected: np.ndarray,
    num_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    default_pred = expert_predictions(arrays, default_expert)
    alt_pred = expert_predictions(arrays, alternate_expert(default_expert))
    pred = default_pred.copy()
    pred[selected] = alt_pred[selected]
    default_counts = np.bincount(default_pred, minlength=num_classes).astype(float)
    selected_counts = np.bincount(pred, minlength=num_classes).astype(float)
    return default_counts, selected_counts


def selected_js_drift(
    arrays: dict[str, Any],
    default_expert: str,
    selected: np.ndarray,
    num_classes: int,
) -> float:
    default_counts, selected_counts = selected_prediction_distribution(arrays, default_expert, selected, num_classes)
    return js_divergence_from_counts(selected_counts, default_counts)


def cap_selection_by_js_drift(
    arrays: dict[str, Any],
    default_expert: str,
    selected: np.ndarray,
    scores: np.ndarray,
    cap: float,
    num_classes: int,
) -> np.ndarray:
    capped = selected.copy()
    if selected_js_drift(arrays, default_expert, capped, num_classes) <= float(cap) + 1e-12:
        return capped
    selected_indices = np.flatnonzero(capped)
    # Remove weakest switches first; ties remove later samples first to preserve deterministic behavior.
    removal_order = sorted(selected_indices.tolist(), key=lambda idx: (float(scores[idx]), -int(idx)))
    for idx in removal_order:
        capped[idx] = False
        if selected_js_drift(arrays, default_expert, capped, num_classes) <= float(cap) + 1e-12:
            break
    return capped


def oracle_capture(value: float | None, baseline: float | None, oracle: float | None) -> float | None:
    if value is None or baseline is None or oracle is None:
        return None
    denom = oracle - baseline
    if denom <= 1e-12:
        return None
    return float((value - baseline) / denom)


def evaluate_sparse_policy(
    data: dict[str, Any],
    default_expert: str,
    selected: np.ndarray,
) -> dict[str, Any]:
    arrays = data["arrays"]
    num_classes = data["num_classes"]
    default_pred = expert_predictions(arrays, default_expert)
    alt_pred = expert_predictions(arrays, alternate_expert(default_expert))
    pred = default_pred.copy()
    pred[selected] = alt_pred[selected]
    y_true = arrays["y_true"]
    candidates = candidate_mask(arrays, default_expert)
    default_correct = default_pred == y_true
    alt_correct = alt_pred == y_true
    neutral = (selected & (alt_correct == default_correct))
    return {
        "pred": pred,
        "metrics": metrics_for(y_true, pred, num_classes),
        "conflict_metrics": metrics_for(y_true[candidates], pred[candidates], num_classes),
        "switch_n": int(selected.sum()),
        "switch_rate": float(selected.mean()) if selected.size else 0.0,
        "conflict_switch_rate": float(selected[candidates].mean()) if int(candidates.sum()) else 0.0,
        "correct_switches": int((selected & alt_correct & ~default_correct).sum()),
        "harmful_switches": int((selected & ~alt_correct & default_correct).sum()),
        "neutral_switches": int(neutral.sum()),
    }


def analyze_policy_grid(
    target_name: str,
    target_data: dict[str, Any],
    source_data: dict[str, dict[str, Any]],
    default_mode: str,
    scorers: list[str],
    budgets: list[float],
    gain_thresholds: list[float],
    precision_thresholds: list[float],
    js_drift_caps: list[float],
    n_bins: int,
    min_bucket_n: int,
    smoothing: float,
    allow_negative_source_gain: bool,
    write_all_samples: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if default_mode == "domain_prior":
        default_expert, prior_info = choose_domain_prior_default(source_data)
    elif default_mode in {"encoder", "llm"}:
        default_expert = default_mode
        prior_info = {"fixed_default": default_mode}
    else:
        raise ValueError(f"Unsupported default mode: {default_mode}")

    calibration = build_source_calibration(
        target_name,
        source_data,
        default_expert,
        n_bins,
        min_bucket_n,
        smoothing,
    )
    source_gain, source_precision, used_levels, used_keys = lookup_calibration_scores(
        target_data["arrays"],
        default_expert,
        calibration,
    )
    candidates = candidate_mask(target_data["arrays"], default_expert)
    single = target_single_metrics(target_data)
    oracle_pred, _oracle_sources, oracle_metrics = target_oracle(target_data)
    encoder_f1 = single["encoder"]["f1_macro"]
    llm_f1 = single["llm"]["f1_macro"]
    best_single_f1 = max(encoder_f1, llm_f1)
    conflict = conflict_mask(target_data["arrays"])
    conflict_encoder_acc = metrics_for(
        target_data["arrays"]["y_true"][conflict],
        target_data["arrays"]["encoder_pred"][conflict],
        target_data["num_classes"],
    )["accuracy"]
    conflict_llm_acc = metrics_for(
        target_data["arrays"]["y_true"][conflict],
        target_data["arrays"]["llm_pred"][conflict],
        target_data["num_classes"],
    )["accuracy"]
    conflict_oracle_acc = metrics_for(
        target_data["arrays"]["y_true"][conflict],
        oracle_pred[conflict],
        target_data["num_classes"],
    )["accuracy"]

    table_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    source_names = ",".join(source_data.keys())

    def append_policy_rows(
        scorer: str,
        scores: np.ndarray,
        selected: np.ndarray,
        budget_n: int,
        eligible_n: int,
        selection_mode: str,
        selection_value: float,
        js_drift_cap: float | None = None,
        pre_cap_switch_n: int | None = None,
    ) -> None:
        selected_conflict_fraction = float(selected[candidates].mean()) if int(candidates.sum()) else 0.0
        evaluation = evaluate_sparse_policy(target_data, default_expert, selected)
        drift = selected_js_drift(
            target_data["arrays"],
            default_expert,
            selected,
            target_data["num_classes"],
        )
        selected_f1 = evaluation["metrics"]["f1_macro"]
        row = {
            "dataset": target_name,
            "target_domain": dataset_domain(target_name),
            "n": int(target_data["arrays"]["y_true"].shape[0]),
            "source_datasets": source_names,
            "default_mode": default_mode,
            "resolved_default": default_expert,
            "alternate_expert": alternate_expert(default_expert),
            "scorer": scorer,
            "selection_mode": selection_mode,
            "selection_value": float(selection_value),
            "js_drift_cap": js_drift_cap,
            "selected_js_drift_vs_default": drift,
            "pre_cap_switch_n": pre_cap_switch_n,
            "budget_conflict_fraction": selected_conflict_fraction,
            "budget_conflict_n": int(budget_n),
            "eligible_n": int(eligible_n),
            "selected_switch_n": evaluation["switch_n"],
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
            "selected_switch_rate": evaluation["switch_rate"],
            "selected_conflict_switch_rate": evaluation["conflict_switch_rate"],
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
        sample_indices = np.arange(selected.shape[0]) if write_all_samples else np.flatnonzero(selected)
        for idx in sample_indices:
            arrays = target_data["arrays"]
            selected_pred = int(evaluation["pred"][idx])
            sample_rows.append(
                {
                    "dataset": target_name,
                    "sample_id": arrays["sample_ids"][idx],
                    "default_mode": default_mode,
                    "resolved_default": default_expert,
                    "scorer": scorer,
                    "selection_mode": selection_mode,
                    "selection_value": float(selection_value),
                    "js_drift_cap": js_drift_cap,
                    "selected_js_drift_vs_default": drift,
                    "pre_cap_switch_n": pre_cap_switch_n,
                    "budget_conflict_fraction": selected_conflict_fraction,
                    "source_gain": float(source_gain[idx]),
                    "source_precision": float(source_precision[idx]),
                    "calibration_level": used_levels[idx],
                    "calibration_key": used_keys[idx],
                    "score": float(scores[idx]),
                    "eligible_conflict": bool(candidates[idx]),
                    "selected_switch": bool(selected[idx]),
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
                    "selected_correct": bool(selected_pred == int(arrays["y_true"][idx])),
                }
            )

    def append_policy_with_optional_caps(
        scorer: str,
        scores: np.ndarray,
        selected: np.ndarray,
        budget_n: int,
        eligible_n: int,
        selection_mode: str,
        selection_value: float,
    ) -> None:
        append_policy_rows(scorer, scores, selected, budget_n, eligible_n, selection_mode, selection_value)
        if selection_mode == "budget" and abs(float(selection_value)) <= 1e-12:
            return
        for cap in js_drift_caps:
            capped = cap_selection_by_js_drift(
                target_data["arrays"],
                default_expert,
                selected,
                scores,
                cap,
                target_data["num_classes"],
            )
            append_policy_rows(
                scorer,
                scores,
                capped,
                int(budget_n),
                int(eligible_n),
                f"{selection_mode}_js_cap",
                selection_value,
                js_drift_cap=float(cap),
                pre_cap_switch_n=int(selected.sum()),
            )

    for scorer in scorers:
        scores = score_candidates(target_data["arrays"], default_expert, scorer, source_gain)
        conservative = (scorer != "uncertainty") and not allow_negative_source_gain
        for budget in budgets:
            selected, budget_n, eligible_n = select_switches(
                scores,
                candidates,
                budget,
                source_gain,
                conservative,
            )
            append_policy_with_optional_caps(scorer, scores, selected, budget_n, eligible_n, "budget", float(budget))

    threshold_scores = score_candidates(target_data["arrays"], default_expert, "source_gain", source_gain)
    for threshold in gain_thresholds:
        selected, budget_n, eligible_n = select_by_gain_threshold(source_gain, candidates, threshold)
        append_policy_with_optional_caps(
            "source_gain",
            threshold_scores,
            selected,
            budget_n,
            eligible_n,
            "gain_threshold",
            threshold,
        )

    for threshold in precision_thresholds:
        selected, budget_n, eligible_n = select_by_precision_threshold(
            source_precision,
            source_gain,
            candidates,
            threshold,
        )
        append_policy_with_optional_caps(
            "source_precision",
            source_precision,
            selected,
            budget_n,
            eligible_n,
            "precision_threshold",
            threshold,
        )

    details = {
        "target_dataset": target_name,
        "default_mode": default_mode,
        "resolved_default": default_expert,
        "alternate_expert": alternate_expert(default_expert),
        "source_prior": prior_info,
        "source_datasets": list(source_data.keys()),
        "calibration": {
            key: value
            for key, value in calibration.items()
            if key not in {"scores", "rows"}
        },
        "target_source_gain_counts": {
            "positive": int((source_gain[candidates] > 0.0).sum()),
            "zero": int((np.abs(source_gain[candidates]) <= 1e-12).sum()),
            "negative": int((source_gain[candidates] < 0.0).sum()),
            "candidate_n": int(candidates.sum()),
        },
    }
    return table_rows, sample_rows, calibration["rows"], details


def summarize_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    skip = {
        "dataset",
        "target_domain",
        "source_datasets",
        "default_mode",
        "resolved_default",
        "alternate_expert",
        "scorer",
        "selection_mode",
        "js_drift_cap",
        "budget_conflict_fraction",
        "n",
        "budget_conflict_n",
        "eligible_n",
        "selected_switch_n",
        "conflict_n",
    }
    value_fields = [field for field in TABLE_FIELDS if field not in skip]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cap = row.get("js_drift_cap")
        cap_key = "none" if cap is None or cap == "" else f"{float(cap):.4f}"
        key = "|".join(
            [
                str(row["default_mode"]),
                str(row["scorer"]),
                str(row.get("selection_mode", "budget")),
                f"{float(row.get('selection_value', row['budget_conflict_fraction'])):.4f}",
                cap_key,
            ]
        )
        groups[key].append(row)
    by_policy = {}
    for key, policy_rows in sorted(groups.items()):
        by_policy[key] = {
            "n_datasets": len(policy_rows),
            "n_total": int(sum(int(row["n"]) for row in policy_rows)),
            "resolved_default_counts": {
                str(key): int(value)
                for key, value in Counter(row["resolved_default"] for row in policy_rows).items()
            },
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


def write_grouped_best_effort(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TABLE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in TABLE_FIELDS})


def main() -> int:
    args = parse_args()
    datasets = split_csv(args.datasets)
    default_modes = split_csv(args.default_modes)
    scorers = split_csv(args.scorers)
    budgets = parse_float_csv(args.budgets)
    gain_thresholds = parse_float_csv(args.gain_thresholds)
    precision_thresholds = parse_float_csv(args.precision_thresholds)
    js_drift_caps = parse_float_csv(args.js_drift_caps)
    for mode in default_modes:
        if mode not in {"encoder", "llm", "domain_prior"}:
            raise ValueError(f"Unsupported default mode {mode!r}")
    for scorer in scorers:
        if scorer not in {"source_gain", "source_gain_x_uncertainty", "uncertainty"}:
            raise ValueError(f"Unsupported scorer {scorer!r}")
    for budget in budgets:
        if budget < 0.0 or budget > 1.0:
            raise ValueError(f"Budget must be in [0, 1], got {budget}")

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
    calibration_rows: list[dict[str, Any]] = []
    by_dataset: dict[str, Any] = {}
    for target in datasets:
        source_names = source_names_for_target(target, datasets, args.source_group_mode)
        source_data = {name: prepared[name] for name in source_names}
        by_dataset[target] = {
            "target_domain": dataset_domain(target),
            "source_datasets": source_names,
            "policies": {},
        }
        for default_mode in default_modes:
            rows, samples, calibration, details = analyze_policy_grid(
                target,
                prepared[target],
                source_data,
                default_mode,
                scorers,
                budgets,
                gain_thresholds,
                precision_thresholds,
                js_drift_caps,
                args.n_bins,
                args.min_bucket_n,
                args.smoothing,
                args.allow_negative_source_gain,
                args.write_all_samples,
            )
            table_rows.extend(rows)
            calibration_rows.extend(calibration)
            sample_rows.extend(samples)
            by_dataset[target]["policies"][default_mode] = details
        print(
            json.dumps(
                {
                    "dataset": target,
                    "source_datasets": source_names,
                    "rows": len([row for row in table_rows if row["dataset"] == target]),
                },
                ensure_ascii=True,
                sort_keys=True,
            ),
            flush=True,
        )

    summary = {
        "method": "ttca_target_side_sparse_gate_diagnostic",
        "deployable_with_respect_to_target_labels": True,
        "uses_target_test_labels_for_router_training_or_selection": False,
        "uses_target_test_labels_for_evaluation": True,
        "notes": [
            "This run freezes both the static-base encoder and released in-context LLM predictions.",
            "Target labels are used only after fixed budgets/scores have produced predictions.",
            "Because released LLM predictions already cover the test split, this is a switch/adoption-budget diagnostic, not a true pre-call API-budget experiment.",
            "domain_prior chooses the default expert from source datasets only.",
            "source_gain scorers use source-domain labels to build calibration buckets; target-side decisions use unlabeled target features and fixed budgets.",
        ],
        "run_dir": str(run_dir),
        "datasets": datasets,
        "domain_groups": DOMAIN_GROUPS,
        "device": args.device,
        "timecap_data_root": args.timecap_data_root,
        "source_group_mode": args.source_group_mode,
        "default_modes": default_modes,
        "scorers": scorers,
        "budgets": budgets,
        "gain_thresholds": gain_thresholds,
        "precision_thresholds": precision_thresholds,
        "js_drift_caps": js_drift_caps,
        "n_bins": args.n_bins,
        "min_bucket_n": args.min_bucket_n,
        "smoothing": args.smoothing,
        "allow_negative_source_gain": bool(args.allow_negative_source_gain),
        "by_dataset": by_dataset,
        "dataset_average": summarize_table(table_rows),
    }

    write_json(run_dir / "summary.json", summary)
    write_csv(run_dir / "risk_coverage_table.csv", table_rows, TABLE_FIELDS)
    write_text(run_dir / "risk_coverage_table.md", markdown_table(table_rows, TABLE_FIELDS))
    write_csv(run_dir / "calibration_table.csv", calibration_rows, CALIBRATION_FIELDS)
    write_text(run_dir / "calibration_table.md", markdown_table(calibration_rows, CALIBRATION_FIELDS))
    write_jsonl(run_dir / "samples.jsonl", sample_rows)
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
