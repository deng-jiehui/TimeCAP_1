from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[4]
RUNS_ROOT = REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "runs_fnspid_structured"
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

PAPER_TIMECAP = {
    "weather_ny": (0.676, 0.745),
    "weather_sf": (0.632, 0.676),
    "weather_hs": (0.614, 0.675),
    "finance_sp500": (0.398, 0.546),
    "finance_nikkei": (0.428, 0.640),
    "healthcare_mortality": (0.947, 1.000),
    "healthcare_positive": (0.962, 0.995),
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def metric(obj: dict[str, Any], key: str, name: str) -> float | None:
    value = obj.get(key)
    if not isinstance(value, dict):
        return None
    return as_float(value.get(name))


def fmt(value: Any) -> str:
    parsed = as_float(value)
    return "-" if parsed is None else f"{parsed:.3f}"


def mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return float(sum(present) / len(present))


def candidate_status(run_name: str) -> str:
    if run_name.startswith("expdoc_v1_"):
        return "expdoc_fixed_family"
    if run_name.startswith(("weather_", "healthcare_", "timecap_finance_")):
        return "historical_candidate_pool"
    return "other_historical_pool"


def collect_mystructured_candidates() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(RUNS_ROOT.glob("**/mystructured_released_incontext*.json")):
        payload = read_json(path)
        summary_path = path.parent / "summary.json"
        if not summary_path.exists():
            continue
        summary = read_json(summary_path)
        dataset = payload.get("dataset") or summary.get("dataset")
        if dataset not in DATASET_ORDER:
            continue
        val = summary.get("best_val_metrics") or {}
        if not isinstance(val, dict):
            val = {}
        offline_llm = payload.get("offline_llm") or {}
        if not isinstance(offline_llm, dict):
            offline_llm = {}
        rows.append(
            {
                "dataset": dataset,
                "run_name": path.parent.name,
                "candidate_id": f"{path.parent.name}/{path.name}",
                "candidate_status": candidate_status(path.parent.name),
                "source_path": str(path),
                "summary_path": str(summary_path),
                "val_f1": as_float(val.get("f1_macro")),
                "val_auroc": as_float(val.get("auroc")),
                "val_accuracy": as_float(val.get("accuracy")),
                "val_loss": as_float(val.get("loss")),
                "val_n": val.get("n"),
                "base_f1": metric(payload, "eval_base", "f1_macro"),
                "base_auroc": metric(payload, "eval_base", "auroc"),
                "base_accuracy": metric(payload, "eval_base", "accuracy"),
                "fused_f1": metric(payload, "eval_best", "f1_macro"),
                "fused_auroc": metric(payload, "eval_best", "auroc"),
                "fused_accuracy": metric(payload, "eval_best", "accuracy"),
                "eval_n": metric(payload, "eval_best", "n") or metric(payload, "eval_base", "n"),
                "eval_split": payload.get("eval_split"),
                "fusion_mode": offline_llm.get("fusion_mode"),
                "llm_beta_values": offline_llm.get("fixed_beta_values"),
                "llm_confidence_threshold": offline_llm.get("fixed_confidence_threshold"),
            }
        )
    return rows


def selection_key(row: dict[str, Any], selection_metric: str) -> tuple[float, float, float, str]:
    metric_key = {
        "f1_macro": "val_f1",
        "auroc": "val_auroc",
        "accuracy": "val_accuracy",
    }[selection_metric]
    primary = as_float(row.get(metric_key))
    if primary is None:
        primary = float("-inf")
    val_auroc = as_float(row.get("val_auroc"))
    val_accuracy = as_float(row.get("val_accuracy"))
    return (
        primary,
        val_auroc if val_auroc is not None else float("-inf"),
        val_accuracy if val_accuracy is not None else float("-inf"),
        row["candidate_id"],
    )


def select_by_validation(candidates: list[dict[str, Any]], selection_metric: str) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for dataset in DATASET_ORDER:
        dataset_rows = [
            row
            for row in candidates
            if row["dataset"] == dataset and selection_key(row, selection_metric)[0] != float("-inf")
        ]
        if not dataset_rows:
            continue
        selected[dataset] = sorted(
            dataset_rows,
            key=lambda row: (-selection_key(row, selection_metric)[0], -selection_key(row, selection_metric)[1], -selection_key(row, selection_metric)[2], row["candidate_id"]),
        )[0]
    return selected


def metric_pair(row: dict[str, Any], variant: str) -> tuple[float | None, float | None, str]:
    if variant == "base":
        return as_float(row.get("base_f1")), as_float(row.get("base_auroc")), "base"
    if variant == "fixed_incontext":
        return as_float(row.get("fused_f1")), as_float(row.get("fused_auroc")), "fixed_incontext"
    if variant == "test_oracle_base_or_incontext":
        base_f1 = as_float(row.get("base_f1"))
        fused_f1 = as_float(row.get("fused_f1"))
        if base_f1 is None:
            return fused_f1, as_float(row.get("fused_auroc")), "fixed_incontext"
        if fused_f1 is None or base_f1 >= fused_f1:
            return base_f1, as_float(row.get("base_auroc")), "base"
        return fused_f1, as_float(row.get("fused_auroc")), "fixed_incontext"
    raise ValueError(f"Unknown variant: {variant}")


def table_row(method: str, per_dataset: dict[str, tuple[float | None, float | None]]) -> dict[str, str]:
    row: dict[str, str] = {"Method": method}
    f1_values: list[float | None] = []
    auroc_values: list[float | None] = []
    for dataset in DATASET_ORDER:
        f1, auroc = per_dataset.get(dataset, (None, None))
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


def candidate_space_hash(candidates: list[dict[str, Any]]) -> str:
    payload = [
        {
            "candidate_id": row["candidate_id"],
            "dataset": row["dataset"],
            "source_path": row["source_path"],
            "val_f1": row["val_f1"],
            "val_auroc": row["val_auroc"],
            "val_accuracy": row["val_accuracy"],
        }
        for row in sorted(candidates, key=lambda item: item["candidate_id"])
    ]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_report(
    candidates: list[dict[str, Any]],
    selected: dict[str, dict[str, Any]],
    selection_metric: str,
    table_rows: list[dict[str, str]],
    main_base_avg_f1: float | None,
    main_base_avg_auroc: float | None,
    fixed_ic_avg_f1: float | None,
    fixed_ic_avg_auroc: float | None,
) -> str:
    fields = ["Method", "NY", "SF", "HS", "SP", "NK", "MT", "TP", "Avg."]
    selected_rows = []
    for dataset in DATASET_ORDER:
        row = selected.get(dataset)
        if not row:
            continue
        selected_rows.append(
            {
                "dataset": dataset,
                "candidate": row["candidate_id"],
                "val": f"{fmt(row.get('val_f1'))} / {fmt(row.get('val_auroc'))}",
                "base_test": f"{fmt(row.get('base_f1'))} / {fmt(row.get('base_auroc'))}",
                "fixed_ic_test": f"{fmt(row.get('fused_f1'))} / {fmt(row.get('fused_auroc'))}",
                "status": row["candidate_status"],
            }
        )

    paper_avg_f1 = mean([item[0] for item in PAPER_TIMECAP.values()])
    paper_avg_auroc = mean([item[1] for item in PAPER_TIMECAP.values()])
    base_f1_gap = None if main_base_avg_f1 is None or paper_avg_f1 is None else main_base_avg_f1 - paper_avg_f1
    fixed_f1_gap = None if fixed_ic_avg_f1 is None or paper_avg_f1 is None else fixed_ic_avg_f1 - paper_avg_f1

    return (
        "# TimeCAP Table 2 Retrospective Val-Locked Audit\n\n"
        "This audit uses only existing local artifacts. It selects one MyStructured candidate per dataset by "
        f"`best_val_metrics.{selection_metric}` from the training summary, then reports the already saved test metrics. "
        "Because the candidate pool was assembled historically, this is a retrospective validation-lock audit, not a "
        "fully preregistered new experiment.\n\n"
        "Main publishability boundary:\n\n"
        "- `Val-locked base` and `Val-locked fixed in-context` are fixed policies after validation selects the encoder run.\n"
        "- `Selected-run oracle base/IC` chooses base versus in-context by test F1 and is diagnostic only.\n"
        "- The released in-context fusion files do not contain validation-split fusion metrics, so base-vs-fusion cannot be legally chosen from validation with these artifacts alone.\n\n"
        "## Table\n\n"
        + markdown_table(table_rows, fields)
        + "\n## Selected Candidates\n\n"
        + markdown_table(
            selected_rows,
            ["dataset", "candidate", "val", "base_test", "fixed_ic_test", "status"],
        )
        + "\n## Decision\n\n"
        f"- Paper TimeCAP average: F1/AUROC = {fmt(paper_avg_f1)} / {fmt(paper_avg_auroc)}.\n"
        f"- Val-locked base average: F1/AUROC = {fmt(main_base_avg_f1)} / {fmt(main_base_avg_auroc)}; F1 gap vs paper = {fmt(base_f1_gap)}.\n"
        f"- Val-locked fixed in-context average: F1/AUROC = {fmt(fixed_ic_avg_f1)} / {fmt(fixed_ic_avg_auroc)}; F1 gap vs paper = {fmt(fixed_f1_gap)}.\n"
        "- Current artifacts do not support a clean F1 SOTA claim over Table 2. The diagnostic oracle/base-pool views show headroom, but they are not main-result evidence.\n"
    )


def main() -> int:
    selection_metric = "f1_macro"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates = collect_mystructured_candidates()
    selected = select_by_validation(candidates, selection_metric)

    candidate_fields = [
        "dataset",
        "run_name",
        "candidate_id",
        "candidate_status",
        "val_f1",
        "val_auroc",
        "val_accuracy",
        "val_loss",
        "val_n",
        "base_f1",
        "base_auroc",
        "base_accuracy",
        "fused_f1",
        "fused_auroc",
        "fused_accuracy",
        "eval_n",
        "eval_split",
        "fusion_mode",
        "llm_beta_values",
        "llm_confidence_threshold",
        "source_path",
        "summary_path",
    ]
    write_csv(OUT_DIR / "val_locked_mystructured_candidates.csv", candidates, candidate_fields)

    selection_rows = []
    for dataset in DATASET_ORDER:
        row = selected.get(dataset)
        if not row:
            continue
        chosen_f1, chosen_auroc, chosen_policy = metric_pair(row, "test_oracle_base_or_incontext")
        selection_rows.append(
            {
                **row,
                "diagnostic_test_oracle_policy": chosen_policy,
                "diagnostic_test_oracle_f1": chosen_f1,
                "diagnostic_test_oracle_auroc": chosen_auroc,
            }
        )
    write_csv(
        OUT_DIR / "val_locked_mystructured_selection.csv",
        selection_rows,
        candidate_fields + ["diagnostic_test_oracle_policy", "diagnostic_test_oracle_f1", "diagnostic_test_oracle_auroc"],
    )

    paper_metrics = {dataset: PAPER_TIMECAP[dataset] for dataset in DATASET_ORDER}
    base_metrics: dict[str, tuple[float | None, float | None]] = {}
    fixed_ic_metrics: dict[str, tuple[float | None, float | None]] = {}
    diagnostic_oracle_metrics: dict[str, tuple[float | None, float | None]] = {}
    for dataset, row in selected.items():
        base_f1, base_auroc, _ = metric_pair(row, "base")
        fused_f1, fused_auroc, _ = metric_pair(row, "fixed_incontext")
        oracle_f1, oracle_auroc, _ = metric_pair(row, "test_oracle_base_or_incontext")
        base_metrics[dataset] = (base_f1, base_auroc)
        fixed_ic_metrics[dataset] = (fused_f1, fused_auroc)
        diagnostic_oracle_metrics[dataset] = (oracle_f1, oracle_auroc)

    table_rows = [
        table_row("TimeCAP (paper)", paper_metrics),
        table_row("MyStructured val-locked base (retrospective)", base_metrics),
        table_row("MyStructured val-locked fixed IC (retrospective)", fixed_ic_metrics),
        table_row("MyStructured selected-run oracle base/IC (diagnostic)", diagnostic_oracle_metrics),
    ]
    table_fields = ["Method", "NY", "SF", "HS", "SP", "NK", "MT", "TP", "Avg."]
    write_csv(OUT_DIR / "val_locked_mystructured_table.csv", table_rows, table_fields)

    base_avg_f1 = mean([value[0] for value in base_metrics.values()])
    base_avg_auroc = mean([value[1] for value in base_metrics.values()])
    fixed_avg_f1 = mean([value[0] for value in fixed_ic_metrics.values()])
    fixed_avg_auroc = mean([value[1] for value in fixed_ic_metrics.values()])
    report = build_report(
        candidates,
        selected,
        selection_metric,
        table_rows,
        base_avg_f1,
        base_avg_auroc,
        fixed_avg_f1,
        fixed_avg_auroc,
    )
    (OUT_DIR / "val_locked_mystructured_table.md").write_text(report, encoding="utf-8")

    manifest = {
        "status": "ok",
        "protocol_scope": "retrospective_validation_lock_audit",
        "candidate_family": "mystructured_released_incontext_artifacts",
        "candidate_space_hash": candidate_space_hash(candidates),
        "selection_metric": selection_metric,
        "tie_breaker": ["higher val_auroc", "higher val_accuracy", "lexicographically smaller candidate_id"],
        "n_candidates": len(candidates),
        "selected": {dataset: row["candidate_id"] for dataset, row in selected.items()},
        "paper_timecap_avg_f1": mean([item[0] for item in PAPER_TIMECAP.values()]),
        "paper_timecap_avg_auroc": mean([item[1] for item in PAPER_TIMECAP.values()]),
        "val_locked_base_avg_f1": base_avg_f1,
        "val_locked_base_avg_auroc": base_avg_auroc,
        "val_locked_fixed_incontext_avg_f1": fixed_avg_f1,
        "val_locked_fixed_incontext_avg_auroc": fixed_avg_auroc,
        "outputs": {
            "candidates_csv": str(OUT_DIR / "val_locked_mystructured_candidates.csv"),
            "selection_csv": str(OUT_DIR / "val_locked_mystructured_selection.csv"),
            "table_csv": str(OUT_DIR / "val_locked_mystructured_table.csv"),
            "table_md": str(OUT_DIR / "val_locked_mystructured_table.md"),
        },
        "notes": [
            "This is not a fully preregistered experiment because the historical candidate pool already existed and some test metrics were known.",
            "The artifacts do not include validation-split in-context fusion metrics, so selecting base versus fixed in-context by validation is not possible here.",
            "The selected-run oracle base/IC row is diagnostic only because it chooses the better policy after seeing test F1.",
        ],
    }
    write_json(OUT_DIR / "val_locked_mystructured_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
