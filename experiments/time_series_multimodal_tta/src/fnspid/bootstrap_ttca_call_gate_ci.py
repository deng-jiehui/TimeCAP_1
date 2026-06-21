from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from run_collaboration_router_oracle import markdown_table, metrics_for, write_csv, write_json, write_text


DEFAULT_RUN_DIR = (
    Path(__file__).resolve().parents[2]
    / "runs_fnspid_structured"
    / "ttca_sparse_call_gate"
    / "ttca_sparse_call_gate_7ds_streaming_source_threshold_locked_static_base_released_incontext"
)


OUTPUT_FIELDS = [
    "call_gate_mode",
    "call_scorer",
    "call_budget",
    "adoption_mode",
    "adoption_value",
    "js_drift_cap",
    "js_drift_cap_trigger",
    "task_type_binary_threshold",
    "task_type_multi_threshold",
    "n_datasets",
    "n_samples",
    "unweighted_f1",
    "unweighted_f1_ci_low",
    "unweighted_f1_ci_high",
    "weighted_f1",
    "weighted_f1_ci_low",
    "weighted_f1_ci_high",
    "unweighted_acc",
    "unweighted_acc_ci_low",
    "unweighted_acc_ci_high",
    "weighted_acc",
    "weighted_acc_ci_low",
    "weighted_acc_ci_high",
    "unweighted_auroc",
    "unweighted_auroc_ci_low",
    "unweighted_auroc_ci_high",
    "weighted_auroc",
    "weighted_auroc_ci_low",
    "weighted_auroc_ci_high",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Bootstrap confidence intervals for TTCA sparse-call policies from "
            "a run directory's per-sample samples.csv. Use the TTCA runner with "
            "--write_all_samples so every policy has complete sample decisions."
        )
    )
    parser.add_argument("--run_dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--samples", type=Path, default=None)
    parser.add_argument("--output_prefix", type=str, default="bootstrap_ci")
    parser.add_argument("--n_bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--policy_filter",
        default="",
        help=(
            "Optional substring filter matched against the policy key. Use this "
            "to restrict CI to main rows before writing paper artifacts."
        ),
    )
    return parser.parse_args()


def parse_optional_float(value: Any) -> float | None:
    if value in {None, ""}:
        return None
    parsed = float(value)
    if math.isnan(parsed):
        return None
    return parsed


def parse_optional_int(value: Any) -> int | None:
    if value in {None, ""}:
        return None
    parsed = float(value)
    if math.isnan(parsed):
        return None
    return int(parsed)


def parse_optional_probs(value: Any) -> list[float] | None:
    if value in {None, ""}:
        return None
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list):
        return None
    probs = [float(item) for item in parsed]
    if not probs:
        return None
    return probs


def fmt_key_float(value: Any) -> str:
    parsed = parse_optional_float(value)
    return "" if parsed is None else f"{parsed:.4f}"


def policy_key(row: dict[str, str]) -> tuple[str, str, str, str, str, str, str, str, str]:
    return (
        row.get("call_gate_mode", ""),
        row.get("call_scorer", ""),
        fmt_key_float(row.get("call_budget")),
        row.get("adoption_mode", ""),
        fmt_key_float(row.get("adoption_value")),
        fmt_key_float(row.get("js_drift_cap")),
        fmt_key_float(row.get("js_drift_cap_trigger")),
        fmt_key_float(row.get("task_type_binary_threshold")),
        fmt_key_float(row.get("task_type_multi_threshold")),
    )


def key_string(key: tuple[str, ...]) -> str:
    return "|".join(key)


def load_samples(path: Path, policy_filter: str = "") -> dict[tuple[str, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = policy_key(row)
            if policy_filter and policy_filter not in key_string(key):
                continue
            y_true = parse_optional_int(row.get("y_true"))
            selected_pred = parse_optional_int(row.get("selected_pred"))
            if y_true is None or selected_pred is None:
                continue
            selected_probs = parse_optional_probs(row.get("selected_probs"))
            grouped[key].append(
                {
                    "dataset": row["dataset"],
                    "y_true": y_true,
                    "selected_pred": selected_pred,
                    "selected_probs": selected_probs,
                }
            )
    return grouped


def infer_num_classes_by_dataset(rows: list[dict[str, Any]]) -> dict[str, int]:
    values: dict[str, int] = defaultdict(int)
    for row in rows:
        dataset = str(row["dataset"])
        values[dataset] = max(values[dataset], int(row["y_true"]) + 1, int(row["selected_pred"]) + 1)
        if row.get("selected_probs") is not None:
            values[dataset] = max(values[dataset], len(row["selected_probs"]))
    return {dataset: max(1, int(value)) for dataset, value in values.items()}


def metric_values(rows: list[dict[str, Any]], num_classes: int) -> tuple[float, float]:
    y_true = np.asarray([int(row["y_true"]) for row in rows], dtype=int)
    y_pred = np.asarray([int(row["selected_pred"]) for row in rows], dtype=int)
    metrics = metrics_for(y_true, y_pred, num_classes)
    return float(metrics["f1_macro"]), float(metrics["accuracy"])


def auroc_value(rows: list[dict[str, Any]], num_classes: int) -> float | None:
    if not rows or any(row.get("selected_probs") is None for row in rows):
        return None
    y_true = np.asarray([int(row["y_true"]) for row in rows], dtype=int)
    probs = np.asarray([row["selected_probs"] for row in rows], dtype=float)
    try:
        if int(num_classes) == 2:
            return float(roc_auc_score(y_true, probs[:, 1]))
        return float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        return None


def mean_optional(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return float(np.mean(present))


def weighted_optional(values: list[tuple[float | None, int]]) -> float | None:
    present = [(float(value), int(weight)) for value, weight in values if value is not None and int(weight) > 0]
    total = sum(weight for _value, weight in present)
    if total <= 0:
        return None
    return float(sum(value * weight for value, weight in present) / total)


def aggregate_metrics(rows: list[dict[str, Any]], num_classes_by_dataset: dict[str, int]) -> dict[str, float]:
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row["dataset"])].append(row)
    dataset_values = [
        metric_values(dataset_rows, num_classes_by_dataset[dataset])
        for dataset, dataset_rows in by_dataset.items()
    ]
    dataset_aurocs = [
        (auroc_value(dataset_rows, num_classes_by_dataset[dataset]), len(dataset_rows))
        for dataset, dataset_rows in by_dataset.items()
    ]
    total_n = float(sum(len(dataset_rows) for dataset_rows in by_dataset.values())) or 1.0
    weighted_f1 = (
        sum(
            metric_values(dataset_rows, num_classes_by_dataset[dataset])[0] * len(dataset_rows)
            for dataset, dataset_rows in by_dataset.items()
        )
        / total_n
    )
    weighted_acc = (
        sum(
            metric_values(dataset_rows, num_classes_by_dataset[dataset])[1] * len(dataset_rows)
            for dataset, dataset_rows in by_dataset.items()
        )
        / total_n
    )
    result = {
        "unweighted_f1": float(np.mean([value[0] for value in dataset_values])),
        "unweighted_acc": float(np.mean([value[1] for value in dataset_values])),
        "weighted_f1": weighted_f1,
        "weighted_acc": weighted_acc,
    }
    unweighted_auroc = mean_optional([value for value, _weight in dataset_aurocs])
    weighted_auroc = weighted_optional(dataset_aurocs)
    if unweighted_auroc is not None:
        result["unweighted_auroc"] = unweighted_auroc
    if weighted_auroc is not None:
        result["weighted_auroc"] = weighted_auroc
    return result


def bootstrap_policy(
    rows: list[dict[str, Any]],
    n_bootstrap: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    num_classes_by_dataset = infer_num_classes_by_dataset(rows)
    observed = aggregate_metrics(rows, num_classes_by_dataset)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row["dataset"])].append(row)
    dataset_names = sorted(by_dataset)
    boot = {
        "unweighted_f1": [],
        "weighted_f1": [],
        "unweighted_acc": [],
        "weighted_acc": [],
        "unweighted_auroc": [],
        "weighted_auroc": [],
    }
    for _idx in range(int(n_bootstrap)):
        sampled_all: list[dict[str, Any]] = []
        sampled_dataset_metrics: list[tuple[float, float, float | None]] = []
        for dataset in dataset_names:
            dataset_rows = by_dataset[dataset]
            indices = rng.integers(0, len(dataset_rows), size=len(dataset_rows))
            sampled_rows = [dataset_rows[int(index)] for index in indices]
            sampled_all.extend(sampled_rows)
            f1, acc = metric_values(sampled_rows, num_classes_by_dataset[dataset])
            auroc = auroc_value(sampled_rows, num_classes_by_dataset[dataset])
            sampled_dataset_metrics.append((f1, acc, auroc))
        sampled_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in sampled_all:
            sampled_by_dataset[str(row["dataset"])].append(row)
        total_n = float(sum(len(dataset_rows) for dataset_rows in sampled_by_dataset.values())) or 1.0
        boot["weighted_f1"].append(
            sum(
                metric_values(dataset_rows, num_classes_by_dataset[dataset])[0] * len(dataset_rows)
                for dataset, dataset_rows in sampled_by_dataset.items()
            )
            / total_n
        )
        boot["weighted_acc"].append(
            sum(
                metric_values(dataset_rows, num_classes_by_dataset[dataset])[1] * len(dataset_rows)
                for dataset, dataset_rows in sampled_by_dataset.items()
            )
            / total_n
        )
        weighted_auroc = weighted_optional(
            [
                (auroc_value(dataset_rows, num_classes_by_dataset[dataset]), len(dataset_rows))
                for dataset, dataset_rows in sampled_by_dataset.items()
            ]
        )
        boot["unweighted_f1"].append(float(np.mean([value[0] for value in sampled_dataset_metrics])))
        boot["unweighted_acc"].append(float(np.mean([value[1] for value in sampled_dataset_metrics])))
        unweighted_auroc = mean_optional([value[2] for value in sampled_dataset_metrics])
        if unweighted_auroc is not None:
            boot["unweighted_auroc"].append(unweighted_auroc)
        if weighted_auroc is not None:
            boot["weighted_auroc"].append(weighted_auroc)
    result: dict[str, Any] = dict(observed)
    for name, values in boot.items():
        if not values:
            continue
        arr = np.asarray(values, dtype=float)
        result[f"{name}_ci_low"] = float(np.quantile(arr, 0.025))
        result[f"{name}_ci_high"] = float(np.quantile(arr, 0.975))
    result["n_datasets"] = len(dataset_names)
    result["n_samples"] = len(rows)
    return result


def fmt(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, str):
        return value
    return f"{float(value):.4f}"


def main() -> int:
    args = parse_args()
    samples_path = args.samples or (args.run_dir / "samples.csv")
    grouped = load_samples(samples_path, args.policy_filter)
    if not grouped:
        raise RuntimeError(
            f"No complete policy samples found in {samples_path}. "
            "Re-run the TTCA sparse-call runner with --write_all_samples."
        )
    rng = np.random.default_rng(int(args.seed))
    rows: list[dict[str, Any]] = []
    for key, samples in sorted(grouped.items(), key=lambda item: key_string(item[0])):
        stats = bootstrap_policy(samples, args.n_bootstrap, rng)
        row = {
            "call_gate_mode": key[0],
            "call_scorer": key[1],
            "call_budget": parse_optional_float(key[2]),
            "adoption_mode": key[3],
            "adoption_value": parse_optional_float(key[4]),
            "js_drift_cap": parse_optional_float(key[5]),
            "js_drift_cap_trigger": parse_optional_float(key[6]),
            "task_type_binary_threshold": parse_optional_float(key[7]),
            "task_type_multi_threshold": parse_optional_float(key[8]),
            **stats,
        }
        rows.append(row)
    out_prefix = args.run_dir / args.output_prefix
    write_csv(out_prefix.with_suffix(".csv"), rows, OUTPUT_FIELDS)
    write_text(out_prefix.with_suffix(".md"), markdown_table(rows, OUTPUT_FIELDS))
    write_json(
        out_prefix.with_suffix(".json"),
        {
            "run_dir": str(args.run_dir),
            "samples": str(samples_path),
            "n_bootstrap": int(args.n_bootstrap),
            "seed": int(args.seed),
            "policy_filter": args.policy_filter,
            "rows": rows,
        },
    )
    print(markdown_table(rows, OUTPUT_FIELDS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
