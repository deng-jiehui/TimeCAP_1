from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Any


DEFAULT_STRICT_DATASETS = (
    "finance_sp500",
    "finance_nikkei",
    "weather_ny",
    "weather_sf",
    "weather_hs",
    "healthcare_positive",
    "healthcare_mortality",
)

STRICT_ENCODER_RUN_DIRS = {
    "finance_nikkei": "strict_v1_finance_nikkei_phase_summary_tokenxf_e30_seed2026",
    "finance_sp500": "strict_v1_finance_sp500_phase_summary_tokenxf_e30_seed2026",
    "weather_sf": "strict_v1_weather_sf_phase_summary_tokenxf_e30_seed2026",
    "weather_ny": "strict_v1_weather_ny_phase_summary_tokenxf_e30_seed2026",
    "weather_hs": "strict_v1_weather_hs_phase_summary_tokenxf_e30_seed2026",
    "healthcare_mortality": "strict_v1_healthcare_mortality_phase_summary_tokenxf_e30_seed2026",
    "healthcare_positive": "strict_v1_healthcare_positive_phase_summary_tokenxf_e30_seed2026",
}

STRICT_DAILY_ENCODER_RUN_DIRS = {
    "finance_nikkei": "strict_daily_freq_sigmoid_summary_encoder_rerun_v1_finance_nikkei_seed2026",
    "finance_sp500": "strict_daily_freq_sigmoid_summary_encoder_rerun_v1_finance_sp500_seed2026",
    "weather_sf": "strict_daily_freq_sigmoid_summary_encoder_rerun_v1_weather_sf_seed2026",
    "weather_ny": "strict_daily_freq_sigmoid_summary_encoder_rerun_v1_weather_ny_seed2026",
    "weather_hs": "strict_daily_freq_sigmoid_summary_encoder_rerun_v1_weather_hs_seed2026",
    "healthcare_mortality": "strict_daily_freq_sigmoid_summary_encoder_rerun_v1_healthcare_mortality_seed2026",
    "healthcare_positive": "strict_daily_freq_sigmoid_summary_encoder_rerun_v1_healthcare_positive_seed2026",
}

STRICT_CALL_GATE_MODE = "source_threshold"
STRICT_CALL_SCORERS = ("uncertainty",)
STRICT_CALL_BUDGETS = (0.30, 0.50, 1.00)
STRICT_TASK_TYPE_THRESHOLDS = ((0.45, 0.50), (0.50, 0.55), (0.55, 0.60))
STRICT_SOURCE_GROUP_MODE = "domain"
STRICT_N_BINS = 3
STRICT_MIN_BUCKET_N = 5
STRICT_SMOOTHING = 2.0

DISALLOWED_MAIN_PROTOCOL_TERMS = (
    "topk",
    "js_drift_cap",
    "js_drift_caps",
    "js_cap",
    "stream_js_guard",
    "full_batch_js_cap",
    "target_quantile",
    "target_ranking",
    "source_test_labels",
)

FORBIDDEN_LABEL_FIELDS = {
    "y_true",
    "true_label",
    "target",
    "label",
    "label_id",
    "label_text",
    "gold",
    "ground_truth",
}


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def budget_key(value: float) -> str:
    return f"{float(value):.4f}"


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")


def stable_hash(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True))
            handle.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def markdown_table(rows: list[dict[str, Any]], fieldnames: list[str]) -> str:
    lines = [
        "| " + " | ".join(fieldnames) + " |",
        "| " + " | ".join("---" for _field in fieldnames) + " |",
    ]
    for row in rows:
        values = []
        for field in fieldnames:
            value = row.get(field)
            if value is None:
                text = ""
            elif isinstance(value, float):
                text = f"{value:.6g}"
            else:
                text = str(value)
            values.append(text.replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def future_paths(root: Path, dataset: str) -> list[Path]:
    candidates = [
        root / f"{dataset}.jsonl",
        root / f"{dataset}_future.jsonl",
        root / dataset / "records.jsonl",
        root / dataset / "future.jsonl",
    ]
    return [path for path in candidates if path.exists()]


def load_future_records(root: Path, dataset: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in future_paths(root, dataset):
        for row in read_jsonl(path):
            if str(row.get("timecap_dataset", dataset)) != dataset:
                row = dict(row)
                row["timecap_dataset"] = dataset
            rows.append(row)
    return rows


def parse_temporal_value(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    iso_match = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", text)
    if iso_match:
        year, month, day = (int(part) for part in iso_match.groups())
        try:
            return float(date(year, month, day).toordinal())
        except ValueError:
            return None
    year_week = re.fullmatch(r"(\d{4})\s+(\d{1,2})", text)
    if year_week:
        year, week = (int(part) for part in year_week.groups())
        return float(year * 100 + week)
    numeric = re.fullmatch(r"-?\d+(?:\.\d+)?", text)
    if numeric:
        return float(text)
    return None


def trailing_numeric_id(value: Any) -> float | None:
    text = str(value or "")
    match = re.search(r"(-?\d+)$", text)
    if not match:
        return None
    return float(match.group(1))


def infer_order(record: dict[str, Any]) -> tuple[str, float, str]:
    for field in ("prediction_date", "history_window_end", "history_window_start"):
        parsed = parse_temporal_value(record.get(field))
        if parsed is not None:
            return field, parsed, str(record.get(field, ""))
    parsed = trailing_numeric_id(record.get("sample_id"))
    if parsed is not None:
        return "sample_id_trailing_number", parsed, str(record.get("sample_id", ""))
    raise ValueError(f"Cannot infer chronological order for sample_id={record.get('sample_id')!r}")


def chronological_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    decorated = []
    for idx, record in enumerate(records):
        field, value, raw = infer_order(record)
        decorated.append((value, str(record.get("sample_id", "")), idx, field, raw, record))
    decorated.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[-1] for item in decorated]


def candidate_space() -> dict[str, Any]:
    return {
        "call_gate_modes": [STRICT_CALL_GATE_MODE],
        "call_scorers": list(STRICT_CALL_SCORERS),
        "call_budgets": [float(value) for value in STRICT_CALL_BUDGETS],
        "task_type_thresholds": [
            {"binary": float(binary), "multi": float(multi)}
            for binary, multi in STRICT_TASK_TYPE_THRESHOLDS
        ],
        "source_group_mode": STRICT_SOURCE_GROUP_MODE,
        "n_bins": STRICT_N_BINS,
        "min_bucket_n": STRICT_MIN_BUCKET_N,
        "smoothing": STRICT_SMOOTHING,
        "disallowed": list(DISALLOWED_MAIN_PROTOCOL_TERMS),
    }


def summary_embedding_path_from_run(
    summary: dict[str, Any],
    fallback: str | None,
    repo_root: Path | None = None,
) -> str | None:
    if summary.get("summary_text_mode", "none") == "none":
        return None
    info = summary.get("summary_text_embeddings")
    if isinstance(info, dict) and info.get("path"):
        path = Path(str(info["path"]))
        if not path.is_absolute() and repo_root is not None:
            path = repo_root / path
        return str(path)
    return fallback


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Strict manifest must be a JSON object: {path}")
    return manifest


def manifest_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_rows(manifest: dict[str, Any], dataset: str, split: str | None = None) -> list[dict[str, Any]]:
    rows = [
        row for row in manifest.get("samples", [])
        if row.get("dataset") == dataset and (split is None or row.get("protocol_split") == split)
    ]
    rows.sort(key=lambda row: (float(row.get("order_value", 0.0)), str(row.get("sample_id", ""))))
    return rows


def manifest_sample_ids(manifest: dict[str, Any], dataset: str, split: str) -> set[str]:
    return {str(row["sample_id"]) for row in manifest_rows(manifest, dataset, split)}


def protocol_records_for_loader(
    records_by_id: dict[str, dict[str, Any]],
    manifest: dict[str, Any],
    dataset: str,
    split_map: dict[str, str],
) -> list[dict[str, Any]]:
    rows = []
    for protocol_split, loader_split in split_map.items():
        for manifest_row in manifest_rows(manifest, dataset, protocol_split):
            sample_id = str(manifest_row["sample_id"])
            source = records_by_id.get(sample_id)
            if source is None:
                raise KeyError(f"Manifest sample {sample_id!r} for {dataset} is missing from loaded records.")
            row = dict(source)
            row["split"] = loader_split
            row["protocol_split"] = protocol_split
            rows.append(row)
    return chronological_records(rows)


def load_prediction_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return read_jsonl(path)
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [row for row in payload if isinstance(row, dict)]
        if isinstance(payload, dict):
            for key in ("rows", "samples", "predictions", "data"):
                value = payload.get(key)
                if isinstance(value, list):
                    return [row for row in value if isinstance(row, dict)]
        raise ValueError(f"Unsupported JSON prediction payload in {path}")
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    raise ValueError(f"Unsupported prediction file extension for {path}")


def prediction_from_row(row: dict[str, Any]) -> int | None:
    for key in ("llm_pred", "pred", "prediction", "class_id"):
        if key in row and row[key] not in {None, ""}:
            return int(row[key])
    return None


def load_prediction_banks(paths: list[Path]) -> dict[str, dict[str, int]]:
    banks: dict[str, dict[str, int]] = {}
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing LLM prediction file: {path}")
        bank: dict[str, int] = {}
        for row in load_prediction_rows(path):
            sample_id = row.get("sample_id")
            pred = prediction_from_row(row)
            if sample_id is None or pred is None:
                continue
            present_forbidden = sorted(field for field in FORBIDDEN_LABEL_FIELDS if field in row)
            if present_forbidden:
                raise ValueError(
                    f"Strict LLM prediction rows must not carry ground truth label fields "
                    f"{present_forbidden}: {path}"
                )
            bank[str(sample_id)] = int(pred)
        key = f"{path.parent.name}/{path.stem}"
        banks[key] = bank
    return banks


def validate_prediction_file_splits(paths: list[Path], allowed_splits: set[str]) -> None:
    blocked = {"test"}
    for path in paths:
        for row in load_prediction_rows(path):
            split = row.get("split")
            if split is None:
                coverage = row.get("coverage")
                if isinstance(coverage, dict):
                    split = coverage.get("split")
            if split is None:
                raise ValueError(
                    f"Prediction file {path} contains a row without split; strict prediction "
                    f"files must declare one of {sorted(allowed_splits)}."
                )
            split_text = str(split)
            if split_text in blocked or split_text not in allowed_splits:
                raise ValueError(
                    f"Prediction file {path} contains split={split_text!r}; allowed splits are "
                    f"{sorted(allowed_splits)} for this strict stage."
                )


def validate_prediction_files_against_manifest(
    paths: list[Path],
    manifest: dict[str, Any],
    allowed_splits: set[str],
) -> None:
    allowed_ids: dict[tuple[str, str], set[str]] = {}
    for dataset in manifest.get("datasets", []):
        for split in allowed_splits:
            allowed_ids[(str(dataset), str(split))] = manifest_sample_ids(manifest, str(dataset), str(split))

    seen: set[tuple[str, str, str, str]] = set()
    for path in paths:
        for row in load_prediction_rows(path):
            present_forbidden = sorted(field for field in FORBIDDEN_LABEL_FIELDS if field in row)
            if present_forbidden:
                raise ValueError(
                    f"Strict LLM prediction rows must not carry ground truth label fields "
                    f"{present_forbidden}: {path}"
                )
            dataset = row.get("dataset")
            sample_id = row.get("sample_id")
            split = row.get("split")
            if dataset is None or sample_id is None or split is None:
                raise ValueError(
                    f"Prediction file {path} rows must include dataset, sample_id, and split."
                )
            dataset_text = str(dataset)
            split_text = str(split)
            sample_id_text = str(sample_id)
            if split_text == "test" or split_text not in allowed_splits:
                raise ValueError(
                    f"Prediction file {path} contains split={split_text!r}; allowed splits are "
                    f"{sorted(allowed_splits)} for this strict stage."
                )
            manifest_ids = allowed_ids.get((dataset_text, split_text))
            if manifest_ids is None:
                raise ValueError(
                    f"Prediction file {path} contains dataset={dataset_text!r}, split={split_text!r}, "
                    "which is not present in the strict manifest."
                )
            if sample_id_text not in manifest_ids:
                raise ValueError(
                    f"Prediction file {path} contains sample_id={sample_id_text!r} outside "
                    f"manifest split {dataset_text}/{split_text}."
                )
            key = (str(path), dataset_text, split_text, sample_id_text)
            if key in seen:
                raise ValueError(
                    f"Prediction file {path} has duplicate row for {dataset_text}/{split_text}/{sample_id_text}."
                )
            seen.add(key)


def prediction_coverage(sample_ids: list[str], banks: dict[str, dict[str, int]]) -> tuple[int, float]:
    covered = sum(1 for sample_id in sample_ids if any(sample_id in bank for bank in banks.values()))
    total = len(sample_ids)
    return covered, (float(covered) / float(total) if total else 0.0)


def assert_manifest_strict_ok(manifest: dict[str, Any]) -> None:
    if manifest.get("status") != "ok":
        raise RuntimeError(
            "Strict protocol manifest is blocked; do not tune or evaluate final results until "
            "the split audit is clean."
        )
    flags = manifest.get("no_peeking_flags", {})
    if flags.get("original_test_preserved") is not True:
        raise RuntimeError("Strict manifest does not certify that the original test split is preserved.")
    if flags.get("final_test_not_used_for_tuning") is not True:
        raise RuntimeError("Strict manifest does not certify that final_test is excluded from tuning.")


def json_safe(value: Any) -> Any:
    try:
        import numpy as np
    except Exception:  # pragma: no cover
        np = None
    if np is not None:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return [json_safe(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value
