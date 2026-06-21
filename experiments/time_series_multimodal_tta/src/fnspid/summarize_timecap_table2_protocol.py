from __future__ import annotations

import csv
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

PAPER_TIMECP = {
    "weather_ny": (0.625, 0.706),
    "weather_sf": (0.603, 0.607),
    "weather_hs": (0.544, 0.593),
    "finance_sp500": (0.330, 0.510),
    "finance_nikkei": (0.364, 0.532),
    "healthcare_mortality": (0.842, 0.946),
    "healthcare_positive": (0.949, 0.956),
}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def fmt(value: Any) -> str:
    if value is None or value == "":
        return "-"
    return f"{float(value):.3f}"


def markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    return "\n".join(lines) + "\n"


def add_paper_rows(rows: list[dict[str, Any]]) -> None:
    for method, values in [
        ("TimeCP (paper)", PAPER_TIMECP),
        ("TimeCAP (paper)", PAPER_TIMECAP),
    ]:
        for dataset, (f1, auroc) in values.items():
            rows.append(
                {
                    "method": method,
                    "dataset": dataset,
                    "f1": f1,
                    "auroc": auroc,
                    "n": "",
                    "source_path": "docs/papers/timecap_aaai2025_paper.pdf Table 2",
                    "protocol_status": "paper_reference",
                    "selection_note": "paper reported value",
                }
            )


def add_reproduction_rows(rows: list[dict[str, Any]]) -> None:
    combined = read_csv_rows(REPO_ROOT / "artifacts" / "reproduction" / "combined_metrics.csv")
    for row in combined:
        method = row["method"]
        dataset = row["dataset"]
        if dataset not in DATASET_ORDER:
            continue
        if method == "text":
            label = "TimeCP released text (local)"
        elif method == "in_context":
            label = "Released in-context (local)"
        elif method == "encoder":
            label = "TimeCAP encoder (local)"
        else:
            continue
        rows.append(
            {
                "method": label,
                "dataset": dataset,
                "f1": row.get("f1_macro", ""),
                "auroc": row.get("auroc", ""),
                "n": row.get("n", ""),
                "source_path": "artifacts/reproduction/combined_metrics.csv",
                "protocol_status": "fixed_reproduction",
                "selection_note": "offline re-evaluation of released/local fixed outputs",
            }
        )


def json_metric(obj: dict[str, Any], key: str, metric: str) -> Any:
    value = obj.get(key)
    if isinstance(value, dict):
        return value.get(metric)
    return None


def add_mystructured_rows(rows: list[dict[str, Any]]) -> None:
    for path in sorted(RUNS_ROOT.glob("**/mystructured_released_incontext*.json")):
        obj = json.loads(path.read_text(encoding="utf-8"))
        dataset = obj.get("dataset")
        if dataset not in DATASET_ORDER:
            continue
        run_name = path.parent.name
        status = "fixed_run_output"
        note = "single fixed run output; not selected here"
        if run_name.startswith(("weather_", "healthcare_", "timecap_finance_")):
            status = "diagnostic_candidate_pool"
            note = "one of several historical candidates; selecting best after seeing test would be diagnostic"
        base_f1 = json_metric(obj, "eval_base", "f1_macro")
        base_auc = json_metric(obj, "eval_base", "auroc")
        fused_f1 = json_metric(obj, "eval_best", "f1_macro")
        fused_auc = json_metric(obj, "eval_best", "auroc")
        n = json_metric(obj, "eval_best", "n") or json_metric(obj, "eval_base", "n")
        rows.append(
            {
                "method": f"MyStructured base [{run_name}]",
                "dataset": dataset,
                "f1": base_f1,
                "auroc": base_auc,
                "n": n,
                "source_path": str(path),
                "protocol_status": status,
                "selection_note": note,
            }
        )
        rows.append(
            {
                "method": f"MyStructured + released in-context [{run_name}]",
                "dataset": dataset,
                "f1": fused_f1,
                "auroc": fused_auc,
                "n": n,
                "source_path": str(path),
                "protocol_status": status,
                "selection_note": note,
            }
        )


def add_strict_ttca_rows(rows: list[dict[str, Any]]) -> None:
    path = RUNS_ROOT / "ttca_strict_locked_final" / "strict_locked_final_v1" / "summary.json"
    if not path.exists():
        return
    obj = json.loads(path.read_text(encoding="utf-8"))
    for row in obj.get("rows", []):
        dataset = row.get("dataset")
        if dataset not in DATASET_ORDER:
            continue
        budget = row.get("budget_key")
        rows.append(
            {
                "method": f"Strict TTCA locked final budget={budget}",
                "dataset": dataset,
                "f1": row.get("selected_f1"),
                "auroc": row.get("selected_auroc"),
                "n": row.get("n"),
                "source_path": str(path),
                "protocol_status": "strict_no_peeking_final",
                "selection_note": "separate strict protocol; not TimeCAP Table 2 split protocol",
            }
        )


def best_rows_by_dataset(rows: list[dict[str, Any]], allowed_status: set[str]) -> list[dict[str, Any]]:
    out = []
    for dataset in DATASET_ORDER:
        candidates = [
            row for row in rows
            if row.get("dataset") == dataset
            and row.get("protocol_status") in allowed_status
            and row.get("f1") not in (None, "")
        ]
        if not candidates:
            continue
        best = max(candidates, key=lambda row: (float(row["f1"]), float(row["auroc"] or -1.0)))
        out.append(best)
    return out


def summarize_method(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    selected = {row["dataset"]: row for row in rows if row["method"] == method}
    out = {"Method": method}
    f1_values = []
    auc_values = []
    for dataset in DATASET_ORDER:
        row = selected.get(dataset, {})
        f1 = row.get("f1")
        auroc = row.get("auroc")
        out[SHORT[dataset]] = f"{fmt(f1)} / {fmt(auroc)}"
        if f1 not in (None, ""):
            f1_values.append(float(f1))
        if auroc not in (None, ""):
            auc_values.append(float(auroc))
    out["Avg."] = f"{fmt(sum(f1_values) / len(f1_values) if f1_values else None)} / {fmt(sum(auc_values) / len(auc_values) if auc_values else None)}"
    return out


def main() -> int:
    rows: list[dict[str, Any]] = []
    add_paper_rows(rows)
    add_reproduction_rows(rows)
    add_mystructured_rows(rows)
    add_strict_ttca_rows(rows)

    fields = ["method", "dataset", "f1", "auroc", "n", "protocol_status", "selection_note", "source_path"]
    write_csv_rows(OUT_DIR / "all_candidates.csv", rows, fields)

    fixed_methods = [
        "TimeCP (paper)",
        "TimeCAP (paper)",
        "TimeCP released text (local)",
        "Released in-context (local)",
        "TimeCAP encoder (local)",
        "Strict TTCA locked final budget=0.3000",
        "Strict TTCA locked final budget=0.5000",
        "Strict TTCA locked final budget=1.0000",
    ]
    table_rows = [summarize_method(rows, method) for method in fixed_methods]
    table_fields = ["Method", "NY", "SF", "HS", "SP", "NK", "MT", "TP", "Avg."]
    (OUT_DIR / "fixed_protocol_table.md").write_text(
        "# Fixed Protocol Table 2 Audit\n\n"
        + markdown_table(table_rows, table_fields),
        encoding="utf-8",
    )
    write_csv_rows(OUT_DIR / "fixed_protocol_table.csv", table_rows, table_fields)

    diagnostic_best = best_rows_by_dataset(rows, {"diagnostic_candidate_pool", "fixed_run_output"})
    best_table = []
    by_dataset = {row["dataset"]: row for row in diagnostic_best}
    row = {"Method": "Best existing MyStructured candidate (diagnostic test-picked)"}
    f1_values = []
    auc_values = []
    for dataset in DATASET_ORDER:
        item = by_dataset.get(dataset, {})
        row[SHORT[dataset]] = f"{fmt(item.get('f1'))} / {fmt(item.get('auroc'))}"
        if item.get("f1") not in (None, ""):
            f1_values.append(float(item["f1"]))
        if item.get("auroc") not in (None, ""):
            auc_values.append(float(item["auroc"]))
    row["Avg."] = f"{fmt(sum(f1_values) / len(f1_values))} / {fmt(sum(auc_values) / len(auc_values))}"
    best_table.append(row)
    (OUT_DIR / "diagnostic_best_existing_table.md").write_text(
        "# Diagnostic Best Existing Candidate\n\n"
        "This table selects the best historical MyStructured candidate per dataset after seeing test metrics. "
        "Use it only as an upper-bound/triage view, not as a paper main result.\n\n"
        + markdown_table(best_table, table_fields),
        encoding="utf-8",
    )
    write_csv_rows(OUT_DIR / "diagnostic_best_existing_table.csv", best_table, table_fields)

    val_locked_manifest = OUT_DIR / "val_locked_mystructured_manifest.json"
    valtest_family_manifest = OUT_DIR / "valtest_family_manifest.json"
    val_locked_table = OUT_DIR / "val_locked_mystructured_table.md"
    valtest_family_table = OUT_DIR / "valtest_family_audit.md"
    extra_notes = []
    if val_locked_manifest.exists():
        val_locked = json.loads(val_locked_manifest.read_text(encoding="utf-8"))
        extra_notes.append(
            "Retrospective val-locked MyStructured base average "
            f"F1/AUROC = {val_locked.get('val_locked_base_avg_f1'):.4f} / "
            f"{val_locked.get('val_locked_base_avg_auroc'):.4f}; this does not beat paper TimeCAP F1."
        )
    if valtest_family_manifest.exists():
        family = json.loads(valtest_family_manifest.read_text(encoding="utf-8"))
        best_family = family.get("best_full_coverage_by_test") or {}
        if best_family:
            extra_notes.append(
                "Best existing full-coverage val->test family by test F1 is "
                f"{best_family.get('file_name')} with F1/AUROC = "
                f"{best_family.get('mean_test_f1'):.4f} / {best_family.get('mean_test_auroc'):.4f}; "
                "it is close but still below paper TimeCAP F1, and selecting it by test is diagnostic."
            )

    audit_index = (
        "# TimeCAP Table 2 Protocol Audit Index\n\n"
        "This directory separates fixed references, retrospective validation locks, and diagnostic upper-bound views.\n\n"
        "## Files\n\n"
        f"- Fixed protocol table: `{OUT_DIR / 'fixed_protocol_table.md'}`\n"
        f"- Retrospective MyStructured val lock: `{val_locked_table}`\n"
        f"- Full-coverage val/test family audit: `{valtest_family_table}`\n"
        f"- Diagnostic best existing candidate: `{OUT_DIR / 'diagnostic_best_existing_table.md'}`\n\n"
        "## Current Decision\n\n"
        "- Existing clean or retrospective-val-locked artifacts do not currently support a main-result F1 SOTA claim over paper TimeCAP Table 2.\n"
        "- Diagnostic/test-picked views show headroom, so the next clean path is to preregister one candidate family or generate validation LLM predictions and lock the fusion selector before test reporting.\n"
        "- New Table-2-compatible locking path has been added:\n"
        "  - Generate validation-only LLM traces with `generate_timecap_val_llm_predictions.py` or the sequential launcher `run_timecap_val_llm_generation_all.py`.\n"
        "  - Lock one global fusion candidate with `lock_timecap_table2_val_llm_fusion.py`; this script refuses missing/low-coverage validation traces and never reads test predictions or labels.\n"
        "  - Evaluate test with `run_timecap_table2_locked_llm_fusion.py`; this script accepts only `locked_fusion_manifest.json` and rejects tuning arguments on the final command line.\n"
    )
    if extra_notes:
        audit_index += "\n## Notes\n\n" + "\n".join(f"- {note}" for note in extra_notes) + "\n"
    audit_index += "\nUntil the validation LLM traces finish and a locked manifest is produced, no new SOTA claim should be made from this path.\n"
    (OUT_DIR / "README.md").write_text(audit_index, encoding="utf-8")

    report = {
        "status": "ok",
        "out_dir": str(OUT_DIR),
        "n_candidates": len(rows),
        "fixed_table": str(OUT_DIR / "fixed_protocol_table.md"),
        "diagnostic_table": str(OUT_DIR / "diagnostic_best_existing_table.md"),
        "val_locked_mystructured_table": str(val_locked_table) if val_locked_table.exists() else None,
        "valtest_family_audit": str(valtest_family_table) if valtest_family_table.exists() else None,
        "audit_index": str(OUT_DIR / "README.md"),
        "notes": [
            "Strict TTCA locked final is a separate no-peeking protocol, not the original TimeCAP Table 2 protocol.",
            "Historical MyStructured candidate pools include multiple test-evaluated runs; choosing the max is diagnostic unless a val-locked rule is reconstructed.",
            *extra_notes,
        ],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
