from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[4]
RUNS_ROOT = REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "runs_fnspid_structured"
REPRO_ROOT = REPO_ROOT / "artifacts" / "reproduction"
OUT_DIR = RUNS_ROOT / "timecap_table2_protocol_audit"

DATASET_ORDER = [
    "weather_ny",
    "weather_sf",
    "weather_hs",
    "finance_sp500",
    "finance_nikkei",
    "healthcare_mortality",
    "healthcare_positive",
]

SHORT = {
    "weather_ny": "NY",
    "weather_sf": "SF",
    "weather_hs": "HS",
    "finance_sp500": "SP",
    "finance_nikkei": "NK",
    "healthcare_mortality": "MT",
    "healthcare_positive": "TP",
}

PAPER_TIMECAP_F1 = 0.6652857142857143
PAPER_TIMECAP_AUROC = 0.7538571428571429

METRIC_KEYS = [
    "test_metrics",
    "eval_best",
    "eval_strict",
    "eval_fused",
    "test_tda_metrics_before_incontext_tta",
    "base_test_metrics_before_incontext_tta",
    "eval_base",
]


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        if path.stat().st_size > 20_000_000:
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return value if isinstance(value, dict) else None


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fmt(value: Any) -> str:
    parsed = as_float(value)
    return "-" if parsed is None else f"{parsed:.3f}"


def mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return float(sum(present) / len(present))


def metric_dict(obj: dict[str, Any], key: str) -> dict[str, Any] | None:
    value = obj.get(key)
    if not isinstance(value, dict):
        return None
    if value.get("f1_macro") is None:
        return None
    return value


def protocol_dict(obj: dict[str, Any]) -> dict[str, Any]:
    protocol = obj.get("unified_tta_ttt_protocol") or obj.get("protocol") or {}
    return protocol if isinstance(protocol, dict) else {}


def llm_dict(obj: dict[str, Any]) -> dict[str, Any]:
    for key in ("test_time_incontext_tta", "offline_llm", "llm"):
        value = obj.get(key)
        if isinstance(value, dict):
            return value
    return {}


def split_name(obj: dict[str, Any]) -> str | None:
    value = obj.get("eval_split") or obj.get("test_split")
    return str(value) if value is not None else None


def is_excluded(path: Path, obj: dict[str, Any], protocol: dict[str, Any]) -> bool:
    haystack = f"{path} {obj.get('method', '')}".lower()
    if "oracle" in haystack:
        return True
    scope = obj.get("protocol_scope") or protocol.get("protocol_scope")
    return scope == "diagnostic"


def collect_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    roots = [RUNS_ROOT, REPRO_ROOT]
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.json")):
            obj = read_json(path)
            if obj is None:
                continue
            dataset = obj.get("dataset")
            if dataset not in DATASET_ORDER:
                continue
            if obj.get("tune_split") != "val" or split_name(obj) != "test":
                continue
            best_tune = obj.get("best_tune") or obj.get("best_tda_tune")
            if not isinstance(best_tune, dict):
                continue
            protocol = protocol_dict(obj)
            if is_excluded(path, obj, protocol):
                continue
            llm = llm_dict(obj)
            scope = obj.get("protocol_scope") or protocol.get("protocol_scope")
            for metric_key in METRIC_KEYS:
                metrics = metric_dict(obj, metric_key)
                if metrics is None:
                    continue
                family_id = f"{path.name}|{metric_key}|{obj.get('method')}"
                rows.append(
                    {
                        "dataset": dataset,
                        "family_id": family_id,
                        "file_name": path.name,
                        "metric_key": metric_key,
                        "method": obj.get("method"),
                        "protocol_scope": scope,
                        "validation_llm_usage": protocol.get("validation_llm_usage"),
                        "incontext_split": protocol.get("incontext_split"),
                        "llm_fusion_mode": llm.get("fusion_mode"),
                        "llm_selection_usage": llm.get("llm_selection_usage"),
                        "val_f1": as_float(best_tune.get("f1_macro")),
                        "val_auroc": as_float(best_tune.get("auroc")),
                        "val_accuracy": as_float(best_tune.get("accuracy")),
                        "test_f1": as_float(metrics.get("f1_macro")),
                        "test_auroc": as_float(metrics.get("auroc")),
                        "test_accuracy": as_float(metrics.get("accuracy")),
                        "test_n": metrics.get("n"),
                        "path": str(path),
                        "run_dir": path.parent.name,
                    }
                )
    return rows


def select_family_dataset_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        family = row["family_id"]
        dataset = row["dataset"]
        grouped.setdefault(family, {})
        current = grouped[family].get(dataset)
        candidate_key = (
            as_float(row.get("val_f1")) if as_float(row.get("val_f1")) is not None else float("-inf"),
            as_float(row.get("val_auroc")) if as_float(row.get("val_auroc")) is not None else float("-inf"),
            as_float(row.get("val_accuracy")) if as_float(row.get("val_accuracy")) is not None else float("-inf"),
            -len(str(row.get("path", ""))),
            str(row.get("path", "")),
        )
        if current is None:
            grouped[family][dataset] = row
            continue
        current_key = (
            as_float(current.get("val_f1")) if as_float(current.get("val_f1")) is not None else float("-inf"),
            as_float(current.get("val_auroc")) if as_float(current.get("val_auroc")) is not None else float("-inf"),
            as_float(current.get("val_accuracy")) if as_float(current.get("val_accuracy")) is not None else float("-inf"),
            -len(str(current.get("path", ""))),
            str(current.get("path", "")),
        )
        if candidate_key > current_key:
            grouped[family][dataset] = row
    return grouped


def summarize_families(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = select_family_dataset_rows(rows)
    out: list[dict[str, Any]] = []
    for family, by_dataset in grouped.items():
        coverage = [dataset for dataset in DATASET_ORDER if dataset in by_dataset]
        if not coverage:
            continue
        val_f1 = mean([as_float(by_dataset[dataset].get("val_f1")) for dataset in coverage])
        test_f1 = mean([as_float(by_dataset[dataset].get("test_f1")) for dataset in coverage])
        test_auroc = mean([as_float(by_dataset[dataset].get("test_auroc")) for dataset in coverage])
        first = by_dataset[coverage[0]]
        out.append(
            {
                "family_id": family,
                "coverage_n": len(coverage),
                "mean_val_f1": val_f1,
                "mean_test_f1": test_f1,
                "mean_test_auroc": test_auroc,
                "gap_vs_timecap_f1": None if test_f1 is None else test_f1 - PAPER_TIMECAP_F1,
                "gap_vs_timecap_auroc": None if test_auroc is None else test_auroc - PAPER_TIMECAP_AUROC,
                "file_name": first.get("file_name"),
                "metric_key": first.get("metric_key"),
                "method": first.get("method"),
                "protocol_scope": first.get("protocol_scope"),
                "validation_llm_usage": first.get("validation_llm_usage"),
                "incontext_split": first.get("incontext_split"),
                "llm_fusion_mode": first.get("llm_fusion_mode"),
                "llm_selection_usage": first.get("llm_selection_usage"),
                "coverage": ",".join(coverage),
            }
        )
    return sorted(
        out,
        key=lambda row: (
            -int(row["coverage_n"]),
            -(as_float(row.get("mean_test_f1")) or float("-inf")),
            -(as_float(row.get("mean_test_auroc")) or float("-inf")),
            str(row.get("family_id")),
        ),
    )


def table_row(label: str, by_dataset: dict[str, dict[str, Any]]) -> dict[str, str]:
    row: dict[str, str] = {"Method": label}
    f1_values: list[float | None] = []
    auroc_values: list[float | None] = []
    for dataset in DATASET_ORDER:
        item = by_dataset.get(dataset, {})
        f1 = as_float(item.get("test_f1"))
        auroc = as_float(item.get("test_auroc"))
        row[SHORT[dataset]] = f"{fmt(f1)} / {fmt(auroc)}"
        f1_values.append(f1)
        auroc_values.append(auroc)
    row["Avg."] = f"{fmt(mean(f1_values))} / {fmt(mean(auroc_values))}"
    return row


def markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = collect_rows()
    summary = summarize_families(rows)

    row_fields = [
        "dataset",
        "family_id",
        "file_name",
        "metric_key",
        "method",
        "protocol_scope",
        "validation_llm_usage",
        "incontext_split",
        "llm_fusion_mode",
        "llm_selection_usage",
        "val_f1",
        "val_auroc",
        "val_accuracy",
        "test_f1",
        "test_auroc",
        "test_accuracy",
        "test_n",
        "run_dir",
        "path",
    ]
    summary_fields = [
        "family_id",
        "coverage_n",
        "mean_val_f1",
        "mean_test_f1",
        "mean_test_auroc",
        "gap_vs_timecap_f1",
        "gap_vs_timecap_auroc",
        "file_name",
        "metric_key",
        "method",
        "protocol_scope",
        "validation_llm_usage",
        "incontext_split",
        "llm_fusion_mode",
        "llm_selection_usage",
        "coverage",
    ]
    write_csv(OUT_DIR / "valtest_family_candidates.csv", rows, row_fields)
    write_csv(OUT_DIR / "valtest_family_summary.csv", summary, summary_fields)

    all7 = [row for row in summary if int(row["coverage_n"]) == len(DATASET_ORDER)]
    top_by_test = sorted(
        all7,
        key=lambda row: (-(as_float(row.get("mean_test_f1")) or float("-inf")), -(as_float(row.get("mean_test_auroc")) or float("-inf")), str(row.get("family_id"))),
    )[:10]
    top_by_val = sorted(
        all7,
        key=lambda row: (-(as_float(row.get("mean_val_f1")) or float("-inf")), -(as_float(row.get("mean_test_f1")) or float("-inf")), str(row.get("family_id"))),
    )[:10]

    grouped = select_family_dataset_rows(rows)
    best_test_family = top_by_test[0] if top_by_test else None
    best_val_family = top_by_val[0] if top_by_val else None
    table_rows: list[dict[str, str]] = [
        {
            "Method": "TimeCAP (paper)",
            "NY": "0.676 / 0.745",
            "SF": "0.632 / 0.676",
            "HS": "0.614 / 0.675",
            "SP": "0.398 / 0.546",
            "NK": "0.428 / 0.640",
            "MT": "0.947 / 1.000",
            "TP": "0.962 / 0.995",
            "Avg.": f"{fmt(PAPER_TIMECAP_F1)} / {fmt(PAPER_TIMECAP_AUROC)}",
        }
    ]
    if best_test_family:
        table_rows.append(table_row(f"Best existing full-coverage family by test (diagnostic): {best_test_family['file_name']}", grouped[best_test_family["family_id"]]))
    if best_val_family:
        table_rows.append(table_row(f"Best existing full-coverage family by val (retrospective): {best_val_family['file_name']}", grouped[best_val_family["family_id"]]))

    table_fields = ["Method", "NY", "SF", "HS", "SP", "NK", "MT", "TP", "Avg."]
    write_csv(OUT_DIR / "valtest_family_table.csv", table_rows, table_fields)

    compact_fields = [
        "family_id",
        "coverage_n",
        "mean_val_f1",
        "mean_test_f1",
        "mean_test_auroc",
        "gap_vs_timecap_f1",
        "validation_llm_usage",
        "llm_fusion_mode",
    ]
    md = (
        "# TimeCAP Table 2 Val/Test Family Audit\n\n"
        "This audit scans existing JSON artifacts with `tune_split=val`, `test/eval_split=test`, and a saved `best_tune`. "
        "Rows containing `oracle` or explicit diagnostic protocol scope are excluded.\n\n"
        "Important boundary: for `test_time_incontext_tta` artifacts, the saved protocol usually says "
        "`validation_llm_usage=none`. That means validation selected the non-LLM TDA/cache part, but did not evaluate or choose "
        "the final LLM fusion mode. A fixed LLM fusion mode can be reported only if it was predeclared; choosing the best "
        "`offline_fixed_*` fusion mode after seeing test is diagnostic.\n\n"
        "## Table\n\n"
        + markdown_table(table_rows, table_fields)
        + "\n## Top Full-Coverage Families By Test F1\n\n"
        + markdown_table(top_by_test, compact_fields)
        + "\n## Top Full-Coverage Families By Validation F1\n\n"
        + markdown_table(top_by_val, compact_fields)
        + "\n## Decision\n\n"
        "- The best existing full-coverage family by test F1 is close to TimeCAP but still below the paper average F1.\n"
        "- Current existing artifacts do not provide a clean SOTA-over-TimeCAP main claim.\n"
        "- The minimum clean next experiment is to pre-register one fusion mode, or generate validation LLM predictions and lock the fusion-mode selector on validation before reporting test.\n"
    )
    (OUT_DIR / "valtest_family_audit.md").write_text(md, encoding="utf-8")

    manifest = {
        "status": "ok",
        "n_candidate_rows": len(rows),
        "n_families": len(summary),
        "n_full_coverage_families": len(all7),
        "paper_timecap_avg_f1": PAPER_TIMECAP_F1,
        "paper_timecap_avg_auroc": PAPER_TIMECAP_AUROC,
        "best_full_coverage_by_test": best_test_family,
        "best_full_coverage_by_val": best_val_family,
        "outputs": {
            "candidate_rows": str(OUT_DIR / "valtest_family_candidates.csv"),
            "family_summary": str(OUT_DIR / "valtest_family_summary.csv"),
            "family_table": str(OUT_DIR / "valtest_family_table.csv"),
            "family_report": str(OUT_DIR / "valtest_family_audit.md"),
        },
    }
    write_json(OUT_DIR / "valtest_family_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
