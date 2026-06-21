from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

FNSPID_ROOT = Path(__file__).resolve().parent
SRC_ROOT = FNSPID_ROOT.parent
if str(FNSPID_ROOT) not in sys.path:
    sys.path.insert(0, str(FNSPID_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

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
    / "collaboration_router_oracle"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute diagnostic upper bounds for a frozen encoder + frozen LLM "
            "collaboration router. This uses true labels only to measure the "
            "oracle gap; it is not a deployable router."
        )
    )
    parser.add_argument(
        "--datasets",
        default="finance_sp500,finance_nikkei,weather_ny,weather_sf,weather_hs,healthcare_positive,healthcare_mortality",
    )
    parser.add_argument("--runs_root", default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default="oracle_router_7ds_static_base_released_incontext")
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True))
            handle.write("\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def metrics_for(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict[str, Any]:
    if y_true.size == 0:
        return {
            "n": 0,
            "accuracy": None,
            "f1_macro": None,
            "f1_micro": None,
            "pred_counts": {},
        }
    labels = list(range(num_classes))
    return {
        "n": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y_true, y_pred, labels=labels, average="micro", zero_division=0)),
        "pred_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(y_pred, return_counts=True))},
    }


def subset_metrics(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray, num_classes: int) -> dict[str, Any]:
    return metrics_for(y_true[mask], y_pred[mask], num_classes)


def choose_oracle_predictions(
    y_true: np.ndarray,
    encoder_pred: np.ndarray,
    llm_pred: np.ndarray,
    llm_covered: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    oracle = encoder_pred.copy()
    sources: list[str] = []
    for idx in range(y_true.shape[0]):
        if not bool(llm_covered[idx]):
            oracle[idx] = encoder_pred[idx]
            sources.append("encoder_no_llm")
            continue
        encoder_correct = int(encoder_pred[idx]) == int(y_true[idx])
        llm_correct = int(llm_pred[idx]) == int(y_true[idx])
        if llm_correct and not encoder_correct:
            oracle[idx] = llm_pred[idx]
            sources.append("llm_only_correct")
        elif encoder_correct and not llm_correct:
            oracle[idx] = encoder_pred[idx]
            sources.append("encoder_only_correct")
        elif encoder_correct and llm_correct:
            oracle[idx] = encoder_pred[idx]
            sources.append("both_correct")
        else:
            oracle[idx] = encoder_pred[idx]
            sources.append("both_wrong_encoder_fallback")
    return oracle, sources


def value_delta(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return float(left - right)


def mean_or_none(values: list[float | int | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return float(np.mean(present))


def weighted_mean_or_none(rows: list[dict[str, Any]], value_key: str, weight_key: str) -> float | None:
    weighted_values = [
        (float(row[value_key]), float(row[weight_key]))
        for row in rows
        if row.get(value_key) is not None and row.get(weight_key) is not None and float(row[weight_key]) > 0
    ]
    total_weight = sum(weight for _value, weight in weighted_values)
    if total_weight <= 0:
        return None
    return float(sum(value * weight for value, weight in weighted_values) / total_weight)


def fmt_markdown_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def markdown_table(rows: list[dict[str, Any]], fieldnames: list[str]) -> str:
    header = "| " + " | ".join(fieldnames) + " |"
    separator = "| " + " | ".join("---" for _field in fieldnames) + " |"
    body = [
        "| " + " | ".join(fmt_markdown_value(row.get(field)) for field in fieldnames) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body]) + "\n"


CORE_TABLE_FIELDS = [
    "dataset",
    "n",
    "encoder_f1",
    "llm_f1",
    "best_single_f1",
    "oracle_f1",
    "oracle_gap_f1",
    "encoder_acc",
    "llm_acc",
    "best_single_acc",
    "oracle_acc",
    "oracle_gap_acc",
    "conflict_n",
    "conflict_ratio",
    "agreement_acc",
    "conflict_encoder_acc",
    "conflict_llm_acc",
    "conflict_oracle_acc",
    "encoder_only_correct",
    "llm_only_correct",
    "both_wrong",
]


def core_table_rows(by_dataset: dict[str, Any], datasets: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        result = by_dataset[dataset]
        covered = result["covered"]
        agreement = result["agreement_subset"]["shared_prediction"]
        conflict = result["conflict_subset"]
        source_counts = result["oracle_source_counts"]
        rows.append(
            {
                "dataset": dataset,
                "n": result["n_total"],
                "encoder_f1": covered["encoder"]["f1_macro"],
                "llm_f1": covered["llm"]["f1_macro"],
                "best_single_f1": covered["best_single_f1_macro"],
                "oracle_f1": covered["oracle"]["f1_macro"],
                "oracle_gap_f1": covered["oracle_gain_over_best_single_f1_macro"],
                "encoder_acc": covered["encoder"]["accuracy"],
                "llm_acc": covered["llm"]["accuracy"],
                "best_single_acc": covered["best_single_accuracy"],
                "oracle_acc": covered["oracle"]["accuracy"],
                "oracle_gap_acc": covered["oracle_gain_over_best_single_accuracy"],
                "conflict_n": result["conflict_n"],
                "conflict_ratio": result["conflict_rate_among_covered"],
                "agreement_acc": agreement["accuracy"],
                "conflict_encoder_acc": conflict["encoder"]["accuracy"],
                "conflict_llm_acc": conflict["llm"]["accuracy"],
                "conflict_oracle_acc": conflict["oracle"]["accuracy"],
                "encoder_only_correct": source_counts.get("encoder_only_correct", 0),
                "llm_only_correct": source_counts.get("llm_only_correct", 0),
                "both_wrong": source_counts.get("both_wrong_encoder_fallback", 0),
            }
        )
    return rows


def summarize_dataset_average(rows: list[dict[str, Any]]) -> dict[str, Any]:
    value_fields = [field for field in CORE_TABLE_FIELDS if field not in {"dataset", "n", "conflict_n"}]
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
            "conflict_oracle_acc": weighted_mean_or_none(rows, "conflict_oracle_acc", "conflict_n"),
        },
    }


def analyze_dataset(dataset: str, run_dir: Path, timecap_data_root: str, device: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bundle = collect_static_base_bundle(dataset, run_dir, timecap_data_root, device)
    class_names = tuple(bundle["class_names"])
    num_classes = len(class_names)
    outputs = bundle["outputs"]

    y_true = as_numpy(outputs["labels"]).astype(int)
    sample_ids = [str(item) for item in outputs["sample_ids"]]
    encoder_probs = as_numpy(bundle["base_probs"]).astype(float)
    encoder_pred = as_numpy(bundle["base_pred"]).astype(int)
    encoder_confidence = as_numpy(bundle["base_confidence"]).astype(float)
    encoder_entropy = as_numpy(bundle["base_entropy"]).astype(float)
    llm_probs = as_numpy(bundle["llm_probs"]).astype(float)
    llm_pred = as_numpy(bundle["llm_pred"]).astype(int)
    llm_confidence = as_numpy(bundle["llm_confidence"]).astype(float)
    llm_covered = as_numpy(bundle["llm_coverage"]).astype(float) > 0

    llm_fallback_encoder = encoder_pred.copy()
    llm_fallback_encoder[llm_covered] = llm_pred[llm_covered]
    oracle_pred, oracle_sources = choose_oracle_predictions(y_true, encoder_pred, llm_pred, llm_covered)

    covered_mask = llm_covered
    conflict_mask = covered_mask & (encoder_pred != llm_pred)
    agreement_mask = covered_mask & (encoder_pred == llm_pred)
    encoder_correct = encoder_pred == y_true
    llm_correct = llm_pred == y_true

    covered_encoder_metrics = subset_metrics(y_true, encoder_pred, covered_mask, num_classes)
    covered_llm_metrics = subset_metrics(y_true, llm_pred, covered_mask, num_classes)
    covered_oracle_metrics = subset_metrics(y_true, oracle_pred, covered_mask, num_classes)
    all_encoder_metrics = metrics_for(y_true, encoder_pred, num_classes)
    all_llm_fallback_metrics = metrics_for(y_true, llm_fallback_encoder, num_classes)
    all_oracle_metrics = metrics_for(y_true, oracle_pred, num_classes)

    best_single_f1 = max(
        covered_encoder_metrics["f1_macro"] or 0.0,
        covered_llm_metrics["f1_macro"] or 0.0,
    )
    best_single_acc = max(
        covered_encoder_metrics["accuracy"] or 0.0,
        covered_llm_metrics["accuracy"] or 0.0,
    )

    source_counts = Counter(oracle_sources)
    per_dataset = {
        "dataset": dataset,
        "class_names": list(class_names),
        "n_total": int(y_true.shape[0]),
        "llm_covered": int(covered_mask.sum()),
        "llm_coverage": float(covered_mask.mean()) if y_true.size else 0.0,
        "conflict_n": int(conflict_mask.sum()),
        "agreement_n": int(agreement_mask.sum()),
        "conflict_rate_among_covered": float(conflict_mask.sum() / max(int(covered_mask.sum()), 1)),
        "oracle_source_counts": dict(source_counts),
        "covered": {
            "encoder": covered_encoder_metrics,
            "llm": covered_llm_metrics,
            "oracle": covered_oracle_metrics,
            "best_single_accuracy": float(best_single_acc),
            "best_single_f1_macro": float(best_single_f1),
            "oracle_gain_over_best_single_accuracy": value_delta(covered_oracle_metrics["accuracy"], best_single_acc),
            "oracle_gain_over_best_single_f1_macro": value_delta(covered_oracle_metrics["f1_macro"], best_single_f1),
        },
        "all_with_llm_fallback_encoder": {
            "encoder": all_encoder_metrics,
            "llm_fallback_encoder": all_llm_fallback_metrics,
            "oracle": all_oracle_metrics,
            "oracle_gain_over_encoder_accuracy": value_delta(all_oracle_metrics["accuracy"], all_encoder_metrics["accuracy"]),
            "oracle_gain_over_encoder_f1_macro": value_delta(all_oracle_metrics["f1_macro"], all_encoder_metrics["f1_macro"]),
            "oracle_gain_over_llm_fallback_accuracy": value_delta(
                all_oracle_metrics["accuracy"], all_llm_fallback_metrics["accuracy"]
            ),
            "oracle_gain_over_llm_fallback_f1_macro": value_delta(
                all_oracle_metrics["f1_macro"], all_llm_fallback_metrics["f1_macro"]
            ),
        },
        "conflict_subset": {
            "encoder": subset_metrics(y_true, encoder_pred, conflict_mask, num_classes),
            "llm": subset_metrics(y_true, llm_pred, conflict_mask, num_classes),
            "oracle": subset_metrics(y_true, oracle_pred, conflict_mask, num_classes),
        },
        "agreement_subset": {
            "shared_prediction": subset_metrics(y_true, encoder_pred, agreement_mask, num_classes),
        },
    }

    rows = []
    for idx, sample_id in enumerate(sample_ids):
        rows.append(
            {
                "dataset": dataset,
                "sample_id": sample_id,
                "y_true": int(y_true[idx]),
                "y_true_label": label_name(int(y_true[idx]), class_names),
                "encoder_pred": int(encoder_pred[idx]),
                "encoder_label": label_name(int(encoder_pred[idx]), class_names),
                "encoder_correct": bool(encoder_correct[idx]),
                "encoder_confidence": float(encoder_confidence[idx]),
                "encoder_entropy": float(encoder_entropy[idx]),
                "encoder_probs": [float(value) for value in encoder_probs[idx].tolist()],
                "llm_covered": bool(llm_covered[idx]),
                "llm_pred": int(llm_pred[idx]) if bool(llm_covered[idx]) else None,
                "llm_label": label_name(int(llm_pred[idx]), class_names) if bool(llm_covered[idx]) else None,
                "llm_correct": bool(llm_correct[idx]) if bool(llm_covered[idx]) else None,
                "llm_confidence": float(llm_confidence[idx]) if bool(llm_covered[idx]) else 0.0,
                "llm_probs": [float(value) for value in llm_probs[idx].tolist()] if bool(llm_covered[idx]) else None,
                "conflict": bool(conflict_mask[idx]),
                "agreement": bool(agreement_mask[idx]),
                "oracle_pred": int(oracle_pred[idx]),
                "oracle_label": label_name(int(oracle_pred[idx]), class_names),
                "oracle_source": oracle_sources[idx],
                "oracle_correct": bool(int(oracle_pred[idx]) == int(y_true[idx])),
            }
        )
    return per_dataset, rows


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    y_true = np.asarray([row["y_true"] for row in rows], dtype=int)
    encoder_pred = np.asarray([row["encoder_pred"] for row in rows], dtype=int)
    llm_covered = np.asarray([bool(row["llm_covered"]) for row in rows], dtype=bool)
    llm_pred = np.asarray(
        [int(row["llm_pred"]) if row["llm_pred"] is not None else int(row["encoder_pred"]) for row in rows],
        dtype=int,
    )
    oracle_pred = np.asarray([row["oracle_pred"] for row in rows], dtype=int)
    num_classes = max(max(y_true), max(encoder_pred), max(llm_pred), max(oracle_pred)) + 1
    covered = llm_covered
    conflict = np.asarray([bool(row["conflict"]) for row in rows], dtype=bool)
    agreement = np.asarray([bool(row["agreement"]) for row in rows], dtype=bool)

    encoder_covered = subset_metrics(y_true, encoder_pred, covered, num_classes)
    llm_covered_metrics = subset_metrics(y_true, llm_pred, covered, num_classes)
    oracle_covered = subset_metrics(y_true, oracle_pred, covered, num_classes)
    best_single_f1 = max(encoder_covered["f1_macro"] or 0.0, llm_covered_metrics["f1_macro"] or 0.0)
    best_single_acc = max(encoder_covered["accuracy"] or 0.0, llm_covered_metrics["accuracy"] or 0.0)
    return {
        "n_total": int(len(rows)),
        "llm_covered": int(covered.sum()),
        "llm_coverage": float(covered.mean()),
        "conflict_n": int(conflict.sum()),
        "agreement_n": int(agreement.sum()),
        "conflict_rate_among_covered": float(conflict.sum() / max(int(covered.sum()), 1)),
        "oracle_source_counts": dict(Counter(row["oracle_source"] for row in rows)),
        "covered": {
            "encoder": encoder_covered,
            "llm": llm_covered_metrics,
            "oracle": oracle_covered,
            "best_single_accuracy": float(best_single_acc),
            "best_single_f1_macro": float(best_single_f1),
            "oracle_gain_over_best_single_accuracy": value_delta(oracle_covered["accuracy"], best_single_acc),
            "oracle_gain_over_best_single_f1_macro": value_delta(oracle_covered["f1_macro"], best_single_f1),
        },
        "all_with_llm_fallback_encoder": {
            "encoder": metrics_for(y_true, encoder_pred, num_classes),
            "llm_fallback_encoder": metrics_for(y_true, llm_pred, num_classes),
            "oracle": metrics_for(y_true, oracle_pred, num_classes),
        },
        "conflict_subset": {
            "encoder": subset_metrics(y_true, encoder_pred, conflict, num_classes),
            "llm": subset_metrics(y_true, llm_pred, conflict, num_classes),
            "oracle": subset_metrics(y_true, oracle_pred, conflict, num_classes),
        },
        "agreement_subset": {
            "shared_prediction": subset_metrics(y_true, encoder_pred, agreement, num_classes),
        },
    }


def main() -> int:
    args = parse_args()
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    by_dataset: dict[str, Any] = {}
    for dataset in datasets:
        if dataset not in DATASET_RUN_DIRS:
            raise ValueError(f"Unsupported dataset {dataset!r}. Known: {sorted(DATASET_RUN_DIRS)}")
        dataset_run_dir = Path(args.runs_root) / DATASET_RUN_DIRS[dataset]
        result, rows = analyze_dataset(dataset, dataset_run_dir, args.timecap_data_root, args.device)
        by_dataset[dataset] = result
        all_rows.extend(rows)
        print(
            json.dumps(
                {
                    "dataset": dataset,
                    "n_total": result["n_total"],
                    "llm_covered": result["llm_covered"],
                    "conflict_n": result["conflict_n"],
                    "encoder_f1": result["covered"]["encoder"]["f1_macro"],
                    "llm_f1": result["covered"]["llm"]["f1_macro"],
                    "oracle_f1": result["covered"]["oracle"]["f1_macro"],
                    "oracle_gain": result["covered"]["oracle_gain_over_best_single_f1_macro"],
                },
                ensure_ascii=True,
                sort_keys=True,
            ),
            flush=True,
        )

    table_rows = core_table_rows(by_dataset, datasets)
    summary = {
        "method": "diagnostic_oracle_collaboration_router",
        "deployable": False,
        "uses_test_labels_for_oracle": True,
        "notes": [
            "This run measures an upper bound for routing between frozen static-base encoder and released in-context LLM predictions.",
            "The oracle is diagnostic only and must not be reported as a deployable TTA result.",
            "llm_fallback_encoder uses the LLM prediction when available and the encoder prediction otherwise.",
            "The overall field pools label ids across heterogeneous datasets; use by_dataset, dataset_average, and core_table for cross-dataset macro-F1 conclusions.",
        ],
        "run_dir": str(run_dir),
        "datasets": datasets,
        "device": args.device,
        "timecap_data_root": args.timecap_data_root,
        "by_dataset": by_dataset,
        "dataset_average": summarize_dataset_average(table_rows),
        "core_table": table_rows,
        "overall": aggregate_rows(all_rows),
    }
    write_jsonl(run_dir / "samples.jsonl", all_rows)
    write_json(run_dir / "summary.json", summary)
    write_csv(run_dir / "core_table.csv", table_rows, CORE_TABLE_FIELDS)
    write_text(run_dir / "core_table.md", markdown_table(table_rows, CORE_TABLE_FIELDS))
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
