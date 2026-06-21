from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[4]
RUNS_ROOT = REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "runs_fnspid_structured"
OUT_DIR = RUNS_ROOT / "timecap_table2_protocol_audit"

DATASET_RUNS = {
    "weather_ny": "weather_ny_summary_freq_gate_e50_seed2026",
    "weather_sf": "weather_sf_summary_freq_gate_e50_seed2026",
    "weather_hs": "weather_hs_summary_freq_gate_e50_seed2026",
    "finance_sp500": "timecap_finance_sp500_price_summary_freq_qwen_sigmoid_gated_e50_seed2022",
    "finance_nikkei": "timecap_finance_nikkei_price_summary_freq_qwen_sigmoid_gated_e50_seed2024",
    "healthcare_mortality": "healthcare_mortality_summary_freq_gate_e50_seed2026",
    "healthcare_positive": "healthcare_positive_summary_freq_gate_e50_seed2026",
}

TRACE_NAMES = ["offline_llm_incontext_val.jsonl", "diagnostic_llm_incontext_val.jsonl"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def available(row: dict[str, Any]) -> bool:
    if row.get("llm_pred") is not None:
        return True
    vote_count = row.get("vote_count")
    if isinstance(vote_count, (int, float)) and vote_count > 0:
        return True
    votes = row.get("votes")
    if isinstance(votes, dict) and any(value is not None for value in votes.values()):
        return True
    return False


def audit_trace(dataset: str, run_name: str, trace_name: str) -> dict[str, Any]:
    path = RUNS_ROOT / run_name / trace_name
    rows = read_jsonl(path)
    available_n = sum(1 for row in rows if available(row))
    total_n = len(rows)
    coverage = float(available_n / total_n) if total_n else 0.0
    return {
        "dataset": dataset,
        "run_name": run_name,
        "trace_name": trace_name,
        "path": str(path),
        "exists": path.exists(),
        "total_n": total_n,
        "available_n": available_n,
        "coverage": coverage,
        "blocked": coverage < 0.95,
    }


def markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
    ]
    for row in rows:
        values = []
        for field in fields:
            value = row.get(field, "")
            if field == "coverage" and value != "":
                value = f"{float(value):.3f}"
            values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [
        audit_trace(dataset, run_name, trace_name)
        for dataset, run_name in DATASET_RUNS.items()
        for trace_name in TRACE_NAMES
    ]
    fields = ["dataset", "run_name", "trace_name", "exists", "total_n", "available_n", "coverage", "blocked", "path"]
    write_csv(OUT_DIR / "val_llm_coverage.csv", rows, fields)

    best_by_dataset = {}
    for dataset in DATASET_RUNS:
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        best_by_dataset[dataset] = max(dataset_rows, key=lambda row: (float(row["coverage"]), int(row["available_n"])))
    blocked = [row for row in best_by_dataset.values() if row["blocked"]]
    status = "blocked" if blocked else "ok"
    report = (
        "# Validation LLM Coverage Audit\n\n"
        "This audit checks whether existing validation-split in-context prediction traces are sufficient to lock LLM fusion modes without reading test labels.\n\n"
        + markdown_table(list(best_by_dataset.values()), ["dataset", "run_name", "trace_name", "total_n", "available_n", "coverage", "blocked"])
        + "\n## Decision\n\n"
    )
    if blocked:
        report += (
            "- Status: blocked. Existing validation LLM predictions are essentially unavailable for most datasets.\n"
            "- Therefore current artifacts cannot legally choose among LLM fusion modes on validation.\n"
            "- Clean options: pre-register a single fixed fusion mode before test reporting, or generate full validation LLM predictions and lock the fusion selector on validation.\n"
        )
    else:
        report += "- Status: ok. Validation LLM coverage is sufficient for fusion-mode tuning.\n"
    (OUT_DIR / "val_llm_coverage.md").write_text(report, encoding="utf-8")

    manifest = {
        "status": status,
        "coverage_threshold": 0.95,
        "blocked_datasets": [row["dataset"] for row in blocked],
        "outputs": {
            "csv": str(OUT_DIR / "val_llm_coverage.csv"),
            "report": str(OUT_DIR / "val_llm_coverage.md"),
        },
    }
    (OUT_DIR / "val_llm_coverage_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
