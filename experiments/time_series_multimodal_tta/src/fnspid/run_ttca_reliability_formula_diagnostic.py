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
from sklearn.metrics import roc_auc_score

FNSPID_ROOT = Path(__file__).resolve().parent
SRC_ROOT = FNSPID_ROOT.parent
if str(FNSPID_ROOT) not in sys.path:
    sys.path.insert(0, str(FNSPID_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from run_collaboration_router_lodo_gate import (  # noqa: E402
    DOMAIN_GROUPS,
    DATASET_RUN_DIRS,
    DEFAULT_RUNS_ROOT,
    REPO_ROOT,
    dataset_domain,
    prepare_dataset,
    probability_margin,
    safe_entropy,
    source_names_for_target,
)
from run_collaboration_router_oracle import (  # noqa: E402
    markdown_table,
    mean_or_none,
    write_csv,
    write_json,
    write_text,
)
from run_ttca_sparse_call_gate import coarse_source_scores_no_target_llm  # noqa: E402
from run_ttca_sparse_gate import (  # noqa: E402
    build_source_calibration,
    encoder_uncertainty,
    lookup_calibration_scores,
)


DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_fnspid_structured"
    / "ttca_reliability_formula"
)

PREDICTOR_FIELDS = [
    "scope",
    "dataset",
    "domain",
    "predictor",
    "uses_llm_post_call_signal",
    "n_conflict",
    "n_helpful",
    "n_harmful",
    "n_neutral",
    "mean_realized_gain",
    "mean_score",
    "pearson_y_gain",
    "spearman_y_gain",
    "auc_helpful_vs_harmful",
    "top25_n",
    "top25_precision_helpful",
    "top25_harmful_rate",
    "top25_mean_gain",
    "top50_n",
    "top50_precision_helpful",
    "top50_harmful_rate",
    "top50_mean_gain",
]

DATASET_FIELDS = [
    "dataset",
    "domain",
    "num_classes",
    "n",
    "conflict_n",
    "conflict_ratio",
    "helpful_n",
    "harmful_n",
    "neutral_n",
    "llm_conflict_accuracy",
    "encoder_conflict_accuracy",
    "mean_realized_switch_gain",
    "binary_precision_threshold",
    "proper_gain_threshold",
    "binary_precision_equals_gain",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose whether many TTCA reliability probabilities collapse into a "
            "small number of scalar utilities. This reads existing frozen encoder "
            "and released in-context LLM predictions; it uses labels only for "
            "diagnostic evaluation, not for deployable adaptation."
        )
    )
    parser.add_argument(
        "--datasets",
        default="finance_sp500,finance_nikkei,weather_ny,weather_sf,weather_hs,healthcare_positive,healthcare_mortality",
    )
    parser.add_argument("--runs_root", default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default="ttca_reliability_formula_7ds_static_base_released_incontext")
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--source_group_mode", choices=["all", "domain"], default="domain")
    parser.add_argument("--n_bins", type=int, default=3)
    parser.add_argument("--min_bucket_n", type=int, default=5)
    parser.add_argument("--smoothing", type=float, default=2.0)
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def finite_mean(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return float(values.mean())


def ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranked = np.empty(values.shape[0], dtype=float)
    i = 0
    while i < order.shape[0]:
        j = i + 1
        while j < order.shape[0] and values[order[j]] == values[order[i]]:
            j += 1
        ranked[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranked


def corrcoef_or_none(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    mask = np.isfinite(left) & np.isfinite(right)
    if int(mask.sum()) < 2:
        return None
    left = left[mask]
    right = right[mask]
    if float(np.std(left)) <= 1e-12 or float(np.std(right)) <= 1e-12:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def auc_or_none(y_gain: np.ndarray, score: np.ndarray) -> float | None:
    y_gain = np.asarray(y_gain, dtype=float)
    score = np.asarray(score, dtype=float)
    mask = (y_gain != 0.0) & np.isfinite(score)
    if int(mask.sum()) < 2:
        return None
    y_binary = (y_gain[mask] > 0.0).astype(int)
    if np.unique(y_binary).shape[0] < 2:
        return None
    return float(roc_auc_score(y_binary, score[mask]))


def top_fraction_stats(y_gain: np.ndarray, score: np.ndarray, fraction: float) -> dict[str, Any]:
    y_gain = np.asarray(y_gain, dtype=float)
    score = np.asarray(score, dtype=float)
    valid = np.flatnonzero(np.isfinite(score))
    if valid.shape[0] == 0 or float(fraction) <= 0.0:
        return {"n": 0, "precision_helpful": None, "harmful_rate": None, "mean_gain": None}
    k = int(math.ceil(float(valid.shape[0]) * float(fraction)))
    ordered = sorted(valid.tolist(), key=lambda idx: (-float(score[idx]), int(idx)))
    chosen = np.asarray(ordered[:k], dtype=int)
    if chosen.shape[0] == 0:
        return {"n": 0, "precision_helpful": None, "harmful_rate": None, "mean_gain": None}
    gains = y_gain[chosen]
    return {
        "n": int(chosen.shape[0]),
        "precision_helpful": float((gains > 0.0).mean()),
        "harmful_rate": float((gains < 0.0).mean()),
        "mean_gain": float(gains.mean()),
    }


def predictor_row(
    scope: str,
    dataset: str,
    domain: str,
    predictor: str,
    score: np.ndarray,
    y_gain: np.ndarray,
    uses_llm_post_call_signal: bool,
) -> dict[str, Any]:
    score = np.asarray(score, dtype=float)
    y_gain = np.asarray(y_gain, dtype=float)
    top25 = top_fraction_stats(y_gain, score, 0.25)
    top50 = top_fraction_stats(y_gain, score, 0.50)
    return {
        "scope": scope,
        "dataset": dataset,
        "domain": domain,
        "predictor": predictor,
        "uses_llm_post_call_signal": uses_llm_post_call_signal,
        "n_conflict": int(y_gain.shape[0]),
        "n_helpful": int((y_gain > 0.0).sum()),
        "n_harmful": int((y_gain < 0.0).sum()),
        "n_neutral": int((y_gain == 0.0).sum()),
        "mean_realized_gain": float(y_gain.mean()) if y_gain.size else None,
        "mean_score": finite_mean(score),
        "pearson_y_gain": corrcoef_or_none(score, y_gain),
        "spearman_y_gain": corrcoef_or_none(ranks(score), ranks(y_gain)) if score.size else None,
        "auc_helpful_vs_harmful": auc_or_none(y_gain, score),
        "top25_n": top25["n"],
        "top25_precision_helpful": top25["precision_helpful"],
        "top25_harmful_rate": top25["harmful_rate"],
        "top25_mean_gain": top25["mean_gain"],
        "top50_n": top50["n"],
        "top50_precision_helpful": top50["precision_helpful"],
        "top50_harmful_rate": top50["harmful_rate"],
        "top50_mean_gain": top50["mean_gain"],
    }


def build_predictors(
    arrays: dict[str, Any],
    source_gain: np.ndarray,
    source_precision: np.ndarray,
    coarse_gain: np.ndarray,
    coarse_precision: np.ndarray,
) -> dict[str, tuple[np.ndarray, bool]]:
    llm_probs = np.asarray(arrays["llm_probs"], dtype=float)
    encoder_probs = np.asarray(arrays["encoder_probs"], dtype=float)
    llm_entropy = safe_entropy(llm_probs)
    llm_margin = probability_margin(llm_probs)
    binary_precision_gain = 2.0 * np.asarray(source_precision, dtype=float) - 1.0
    coarse_binary_precision_gain = 2.0 * np.asarray(coarse_precision, dtype=float) - 1.0
    uncertainty = encoder_uncertainty(arrays)
    return {
        "source_expected_gain": (np.asarray(source_gain, dtype=float), False),
        "source_precision_as_binary_gain": (binary_precision_gain, False),
        "coarse_source_expected_gain": (np.asarray(coarse_gain, dtype=float), False),
        "coarse_precision_as_binary_gain": (coarse_binary_precision_gain, False),
        "encoder_uncertainty": (uncertainty, False),
        "source_gain_x_uncertainty": (
            np.maximum(np.asarray(source_gain, dtype=float), 0.0) * (0.5 + 0.5 * uncertainty),
            False,
        ),
        "coarse_gain_x_uncertainty": (
            np.maximum(np.asarray(coarse_gain, dtype=float), 0.0) * (0.5 + 0.5 * uncertainty),
            False,
        ),
        "llm_minus_encoder_confidence": (
            np.asarray(arrays["llm_confidence"], dtype=float) - np.asarray(arrays["encoder_confidence"], dtype=float),
            True,
        ),
        "llm_minus_encoder_margin": (
            llm_margin - np.asarray(arrays["encoder_margin"], dtype=float),
            True,
        ),
        "encoder_minus_llm_entropy": (
            np.asarray(arrays["encoder_entropy"], dtype=float) - llm_entropy,
            True,
        ),
        "postcall_confidence_margin_entropy_mean": (
            (
                (np.asarray(arrays["llm_confidence"], dtype=float) - np.asarray(arrays["encoder_confidence"], dtype=float))
                + (llm_margin - np.asarray(arrays["encoder_margin"], dtype=float))
                + (np.asarray(arrays["encoder_entropy"], dtype=float) - llm_entropy)
            )
            / 3.0,
            True,
        ),
    }


def analyze_dataset(
    target_name: str,
    target_data: dict[str, Any],
    source_data: dict[str, dict[str, Any]],
    n_bins: int,
    min_bucket_n: int,
    smoothing: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    default_expert = "encoder"
    arrays = target_data["arrays"]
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
    coarse_gain, coarse_precision, _coarse_keys = coarse_source_scores_no_target_llm(arrays, calibration)

    covered = arrays["llm_covered"]
    conflict = covered & (arrays["encoder_pred"] != arrays["llm_pred"])
    y_true = arrays["y_true"]
    encoder_correct = arrays["encoder_pred"] == y_true
    llm_correct = arrays["llm_pred"] == y_true
    y_gain_all = llm_correct.astype(int) - encoder_correct.astype(int)
    y_gain = y_gain_all[conflict].astype(float)
    domain = dataset_domain(target_name)
    conflict_n = int(conflict.sum())
    helpful_n = int((y_gain > 0.0).sum())
    harmful_n = int((y_gain < 0.0).sum())
    neutral_n = int((y_gain == 0.0).sum())
    binary_precision_equals_gain = bool(target_data["num_classes"] == 2 and neutral_n == 0)
    dataset_row = {
        "dataset": target_name,
        "domain": domain,
        "num_classes": int(target_data["num_classes"]),
        "n": int(y_true.shape[0]),
        "conflict_n": conflict_n,
        "conflict_ratio": float(conflict.mean()) if conflict.size else 0.0,
        "helpful_n": helpful_n,
        "harmful_n": harmful_n,
        "neutral_n": neutral_n,
        "llm_conflict_accuracy": float(llm_correct[conflict].mean()) if conflict_n else None,
        "encoder_conflict_accuracy": float(encoder_correct[conflict].mean()) if conflict_n else None,
        "mean_realized_switch_gain": float(y_gain.mean()) if conflict_n else None,
        "binary_precision_threshold": 0.5 if target_data["num_classes"] == 2 else None,
        "proper_gain_threshold": 0.0,
        "binary_precision_equals_gain": binary_precision_equals_gain,
    }

    predictors = build_predictors(arrays, source_gain, source_precision, coarse_gain, coarse_precision)
    predictor_rows = []
    masked_predictors: dict[str, np.ndarray] = {}
    for name, (score, uses_llm_post_call_signal) in predictors.items():
        masked = np.asarray(score, dtype=float)[conflict]
        masked_predictors[name] = masked
        predictor_rows.append(
            predictor_row(
                "dataset",
                target_name,
                domain,
                name,
                masked,
                y_gain,
                uses_llm_post_call_signal,
            )
        )
    masked_predictors["__y_gain__"] = y_gain
    return dataset_row, predictor_rows, masked_predictors


def aggregate_predictor_rows(
    masked_by_dataset: dict[str, dict[str, np.ndarray]],
    dataset_to_domain: dict[str, str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    predictor_names = sorted(
        name
        for dataset_scores in masked_by_dataset.values()
        for name in dataset_scores
        if name != "__y_gain__"
    )
    predictor_names = sorted(set(predictor_names))
    scopes: dict[str, list[str]] = {"pooled_all": sorted(masked_by_dataset)}
    for domain in sorted(set(dataset_to_domain.values())):
        scopes[f"pooled_domain:{domain}"] = [
            dataset for dataset, dataset_domain_value in dataset_to_domain.items() if dataset_domain_value == domain
        ]
    for scope, datasets in scopes.items():
        for predictor in predictor_names:
            score_parts = []
            y_parts = []
            for dataset in datasets:
                if predictor not in masked_by_dataset[dataset]:
                    continue
                score_parts.append(masked_by_dataset[dataset][predictor])
                y_parts.append(masked_by_dataset[dataset]["__y_gain__"])
            if not score_parts:
                continue
            score = np.concatenate(score_parts, axis=0)
            y_gain = np.concatenate(y_parts, axis=0)
            rows.append(
                predictor_row(
                    scope,
                    "ALL" if scope == "pooled_all" else scope.split(":", 1)[1],
                    "mixed" if scope == "pooled_all" else scope.split(":", 1)[1],
                    predictor,
                    score,
                    y_gain,
                    predictor
                    in {
                        "llm_minus_encoder_confidence",
                        "llm_minus_encoder_margin",
                        "encoder_minus_llm_entropy",
                        "postcall_confidence_margin_entropy_mean",
                    },
                )
            )
    return rows


def main() -> int:
    args = parse_args()
    datasets = split_csv(args.datasets)
    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    prepared: dict[str, dict[str, Any]] = {}
    for dataset in datasets:
        if dataset not in DATASET_RUN_DIRS:
            raise ValueError(f"Unsupported dataset {dataset!r}. Known: {sorted(DATASET_RUN_DIRS)}")
        dataset_run_dir = Path(args.runs_root) / DATASET_RUN_DIRS[dataset]
        prepared[dataset] = prepare_dataset(dataset, dataset_run_dir, args.timecap_data_root, args.device)

    dataset_rows: list[dict[str, Any]] = []
    predictor_rows: list[dict[str, Any]] = []
    masked_by_dataset: dict[str, dict[str, np.ndarray]] = {}
    dataset_to_domain = {dataset: dataset_domain(dataset) for dataset in datasets}

    for target in datasets:
        source_names = source_names_for_target(target, datasets, args.source_group_mode)
        source_data = {name: prepared[name] for name in source_names}
        dataset_row, rows, masked_predictors = analyze_dataset(
            target,
            prepared[target],
            source_data,
            args.n_bins,
            args.min_bucket_n,
            args.smoothing,
        )
        dataset_rows.append(dataset_row)
        predictor_rows.extend(rows)
        masked_by_dataset[target] = masked_predictors
        print(json.dumps({"dataset": target, "source_datasets": source_names, "conflict_n": dataset_row["conflict_n"]}))

    pooled_rows = aggregate_predictor_rows(masked_by_dataset, dataset_to_domain)
    predictor_rows.extend(pooled_rows)

    best_by_scope: dict[str, dict[str, Any]] = {}
    for row in predictor_rows:
        key = str(row["scope"])
        current = best_by_scope.get(key)
        current_auc = -1.0 if current is None or current.get("auc_helpful_vs_harmful") is None else float(current["auc_helpful_vs_harmful"])
        row_auc = -1.0 if row.get("auc_helpful_vs_harmful") is None else float(row["auc_helpful_vs_harmful"])
        if current is None or row_auc > current_auc:
            best_by_scope[key] = row

    summary = {
        "method": "ttca_reliability_formula_diagnostic",
        "run_dir": str(run_dir),
        "datasets": datasets,
        "domain_groups": DOMAIN_GROUPS,
        "source_group_mode": args.source_group_mode,
        "device": args.device,
        "timecap_data_root": args.timecap_data_root,
        "n_bins": args.n_bins,
        "min_bucket_n": args.min_bucket_n,
        "smoothing": args.smoothing,
        "audit": {
            "deployable": False,
            "uses_target_test_labels_for_formula_evaluation": True,
            "uses_target_test_labels_for_router_training_or_selection": False,
            "uses_source_test_labels_for_calibration": True,
            "notes": [
                "Labels define realized switch gain only for diagnostic validation.",
                "The deployable scalar is estimated from source calibration and unlabeled target signals.",
                "For binary conflicts, source precision and expected gain are equivalent via gain = 2p - 1.",
                "For multi-class conflicts, both experts can be wrong; expected gain p_helpful - p_harmful is the proper scalar.",
            ],
        },
        "dataset_average": {
            "conflict_ratio": mean_or_none([row["conflict_ratio"] for row in dataset_rows]),
            "mean_realized_switch_gain": mean_or_none([row["mean_realized_switch_gain"] for row in dataset_rows]),
        },
        "best_predictor_by_scope": best_by_scope,
    }

    write_json(run_dir / "summary.json", summary)
    write_csv(run_dir / "dataset_gain_table.csv", dataset_rows, DATASET_FIELDS)
    write_text(run_dir / "dataset_gain_table.md", markdown_table(dataset_rows, DATASET_FIELDS))
    write_csv(run_dir / "predictor_screen.csv", predictor_rows, PREDICTOR_FIELDS)
    write_text(run_dir / "predictor_screen.md", markdown_table(predictor_rows, PREDICTOR_FIELDS))
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
