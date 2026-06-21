from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from run_static_evctx_tta_baselines import BASELINE_SPECS, DATASET_RUN_NAMES, FINANCE_DATASETS


EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_ROOT = EXPERIMENT_ROOT / "runs_fnspid_structured"


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def metric(row: dict[str, Any] | None, name: str) -> float | None:
    if not isinstance(row, dict) or row.get(name) is None:
        return None
    value = float(row[name])
    if math.isnan(value):
        return None
    return value


def base_metrics(payload: dict[str, Any]) -> dict[str, Any] | None:
    return (
        payload.get("eval_base")
        or payload.get("base_test_metrics_before_incontext_tta")
        or payload.get("base_test_metrics_before_test_time_tta")
    )


def result_metrics(payload: dict[str, Any]) -> dict[str, Any] | None:
    return (
        payload.get("eval_best")
        or payload.get("eval_fused")
        or payload.get("test_metrics")
        or payload.get("eval_dpe")
        or payload.get("eval_strict")
    )


def static_base_enabled(payload: dict[str, Any]) -> bool:
    stage = payload.get("static_base_stage")
    return (
        isinstance(stage, dict)
        and stage.get("name") == "evidence_context_adapter"
        and stage.get("enabled") is True
    )


def has_base_fallback_marker(value: Any) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"fallback_source", "selection_guard"} and item == "base":
                return True
            if key == "selection_guard" and item == "base_fallback":
                return True
            if key == "selected_nonbase" and item is False:
                return True
            if has_base_fallback_marker(item):
                return True
    elif isinstance(value, list):
        return any(has_base_fallback_marker(item) for item in value)
    return False


def expected_records(runs_root: Path):
    for dataset, run_name in DATASET_RUN_NAMES.items():
        run_dir = runs_root / run_name
        for spec in BASELINE_SPECS:
            if spec.finance_only and dataset not in FINANCE_DATASETS:
                continue
            yield dataset, run_dir, spec, run_dir / spec.output_name


def collect_rows(runs_root: Path, metric_name: str) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for dataset, run_dir, spec, path in expected_records(runs_root):
        row: dict[str, Any] = {
            "family": spec.family,
            "dataset": dataset,
            "artifact": spec.output_name,
            "path": str(path),
            "exists": path.exists(),
        }
        if not path.exists():
            warnings.append(f"missing: {dataset} {spec.family} {path}")
            rows.append(row)
            continue
        payload = read_json(path)
        base = base_metrics(payload)
        result = result_metrics(payload)
        base_value = metric(base, metric_name)
        result_value = metric(result, metric_name)
        row.update(
            {
                "method": payload.get("method"),
                "static_base": static_base_enabled(payload),
                "base": base_value,
                "result": result_value,
                "delta": None if base_value is None or result_value is None else result_value - base_value,
                "accuracy": metric(result, "accuracy"),
                "auroc": metric(result, "auroc"),
                "selection_guard": (payload.get("best_tune") or {}).get("selection_guard")
                if isinstance(payload.get("best_tune"), dict)
                else None,
                "selection_policy": (payload.get("best_tune") or {}).get("selection_policy")
                if isinstance(payload.get("best_tune"), dict)
                else None,
                "has_base_fallback_marker": has_base_fallback_marker(payload),
            }
        )
        if not row["static_base"]:
            warnings.append(f"static base missing/disabled: {dataset} {spec.family}")
        if row["has_base_fallback_marker"]:
            warnings.append(f"base fallback marker present: {dataset} {spec.family}")
        if base_value is None or result_value is None:
            warnings.append(f"missing metric values: {dataset} {spec.family}")
        rows.append(row)
    return rows, warnings


def fmt(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value:.4f}"


def markdown_summary(rows: list[dict[str, Any]]) -> str:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("exists") and row.get("delta") is not None:
            grouped[str(row["family"])].append(row)
    lines = [
        "| baseline family | datasets | mean_delta | min_delta | max_delta | wins | artifact |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    family_order = [spec.family for spec in BASELINE_SPECS]
    seen = set()
    for family in family_order:
        if family in seen:
            continue
        seen.add(family)
        family_rows = grouped.get(family, [])
        if not family_rows:
            continue
        deltas = [float(row["delta"]) for row in family_rows]
        wins = sum(1 for value in deltas if value > 0)
        artifact = family_rows[0]["artifact"]
        lines.append(
            "| "
            + " | ".join(
                [
                    family,
                    str(len(family_rows)),
                    fmt(sum(deltas) / len(deltas)),
                    fmt(min(deltas)),
                    fmt(max(deltas)),
                    f"{wins}/{len(family_rows)}",
                    f"`{artifact}`",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def markdown_detail(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| family | dataset | BaseF1 | ResultF1 | Delta | Accuracy | AUROC | artifact |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        if not row.get("exists"):
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["family"]),
                    f"`{row['dataset']}`",
                    fmt(row.get("base")),
                    fmt(row.get("result")),
                    fmt(row.get("delta")),
                    fmt(row.get("accuracy")),
                    fmt(row.get("auroc")),
                    f"`{row['artifact']}`",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def markdown_base_consistency(rows: list[dict[str, Any]]) -> str:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get("exists") and row.get("base") is not None:
            grouped[str(row["dataset"])].append(float(row["base"]))
    lines = [
        "| dataset | unique_base_f1_min | unique_base_f1_max | span | checked_rows |",
        "|---|---:|---:|---:|---:|",
    ]
    for dataset in DATASET_RUN_NAMES:
        values = grouped.get(dataset, [])
        if not values:
            lines.append(f"| `{dataset}` | NA | NA | NA | 0 |")
            continue
        min_value = min(values)
        max_value = max(values)
        lines.append(
            f"| `{dataset}` | {fmt(min_value)} | {fmt(max_value)} | {fmt(max_value - min_value)} | {len(values)} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize static evidence-context-base TTA baseline artifacts."
    )
    parser.add_argument("--runs_root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--metric", choices=["f1_macro", "accuracy", "auroc"], default="f1_macro")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    rows, warnings = collect_rows(args.runs_root, args.metric)
    if args.format == "json":
        print(json.dumps({"rows": rows, "warnings": warnings}, ensure_ascii=False, allow_nan=True, indent=2))
    else:
        complete = sum(1 for row in rows if row.get("exists"))
        negative = sum(1 for row in rows if row.get("delta") is not None and float(row["delta"]) < 0)
        print(f"checked_files = {complete}")
        print(f"missing_files = {sum(1 for row in rows if not row.get('exists'))}")
        print(f"bad_count = {len(warnings)}")
        print(f"negative_f1_deltas_preserved = {negative}")
        print()
        print("### BaseF1 consistency")
        print()
        print(markdown_base_consistency(rows))
        print()
        print("### Summary")
        print()
        print(markdown_summary(rows))
        print()
        print("### Detail")
        print()
        print(markdown_detail(rows))
        if warnings:
            print()
            print("### Warnings")
            for warning in warnings:
                print(f"- {warning}")
    return 1 if args.strict and warnings else 0


if __name__ == "__main__":
    raise SystemExit(main())
