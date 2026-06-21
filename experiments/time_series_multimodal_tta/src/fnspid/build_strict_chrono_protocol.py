from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FNSPID_ROOT = Path(__file__).resolve().parent
SRC_ROOT = FNSPID_ROOT.parent
if str(FNSPID_ROOT) not in sys.path:
    sys.path.insert(0, str(FNSPID_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import ttt_structured_only as tta  # noqa: E402
from run_conflict_reflection_pilot import REPO_ROOT  # noqa: E402
from strict_ttca_protocol import (  # noqa: E402
    DEFAULT_STRICT_DATASETS,
    candidate_space,
    chronological_records,
    infer_order,
    markdown_table,
    split_csv,
    stable_hash,
    write_csv,
    write_json,
    write_text,
    write_jsonl,
)


DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_fnspid_structured"
    / "ttca_strict_protocol_reset"
)
DEFAULT_FUTURE_DATA_ROOT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "strict_ttca_future_import"
)

AUDIT_FIELDS = [
    "dataset",
    "original_train_n",
    "original_val_n",
    "original_test_n",
    "development_pool_n",
    "train_n",
    "calib_n",
    "dev_n",
    "final_test_n",
    "overlap_n",
    "test_cutoff_order_field",
    "test_cutoff_order_raw",
    "test_cutoff_order_value",
    "status",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the strict chronological TTCA protocol manifest. The original "
            "test split is preserved as final_test and never used for tuning; only "
            "the original train/val pool is re-split into train/calib/dev."
        )
    )
    parser.add_argument(
        "--datasets",
        default=",".join(DEFAULT_STRICT_DATASETS),
        help="Comma-separated TimeCAP datasets to audit.",
    )
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--future_data_root", default=str(DEFAULT_FUTURE_DATA_ROOT))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default="strict_original_test_preserved_v1")
    parser.add_argument("--train_frac", type=float, default=0.60)
    parser.add_argument("--calib_frac", type=float, default=0.20)
    return parser.parse_args()


def schema_payload() -> dict[str, Any]:
    return {
        "description": (
            "Optional extension schema for adding a future holdout. The strict "
            "default protocol preserves the original test split instead."
        ),
        "required_fields": [
            "sample_id",
            "timecap_dataset",
            "prediction_date",
            "history_window_start",
            "history_window_end",
            "ticker",
            "x_price",
            "evidence_state",
            "label_id",
        ],
        "label_policy": (
            "Future records may contain label_id in the private local dataset file for final evaluation, "
            "but strict_split_manifest.json and llm_predictions/*.jsonl must not expose y_true."
        ),
        "split_policy": "The default builder assigns original split=test to protocol_split=final_test.",
        "ordering": "prediction_date is preferred; then history_window_end, history_window_start, and trailing numeric sample_id.",
        "example_record": {
            "sample_id": "finance_sp500_2024-01-02",
            "timecap_dataset": "finance_sp500",
            "prediction_date": "2024-01-02",
            "history_window_start": "2023-12-01",
            "history_window_end": "2023-12-29",
            "ticker": "sp500",
            "x_price": [{"date": "2023-12-29", "open": 0.0, "high": 0.0, "low": 0.0, "close": 0.0}],
            "evidence_state": {"evidence": [], "uncertainty": "medium"},
            "label_id": 0,
        },
    }


def split_development_records(
    records: list[dict[str, Any]],
    train_frac: float,
    calib_frac: float,
) -> dict[str, list[dict[str, Any]]]:
    ordered = chronological_records(records)
    n = len(ordered)
    train_n = int(n * float(train_frac))
    calib_n = int(n * float(calib_frac))
    train_n = max(1, min(train_n, n)) if n else 0
    calib_n = max(1, min(calib_n, n - train_n)) if n - train_n > 1 else max(0, n - train_n)
    return {
        "train": ordered[:train_n],
        "calib": ordered[train_n : train_n + calib_n],
        "dev": ordered[train_n + calib_n :],
    }


def row_without_label(
    dataset: str,
    record: dict[str, Any],
    protocol_split: str,
    original_split: str | None,
    old_cutoff: tuple[str, float, str],
    is_future: bool,
) -> dict[str, Any]:
    order_field, order_value, order_raw = infer_order(record)
    cutoff_field, cutoff_value, cutoff_raw = old_cutoff
    return {
        "dataset": dataset,
        "sample_id": str(record.get("sample_id", "")),
        "protocol_split": protocol_split,
        "original_split": original_split,
        "order_field": order_field,
        "order_value": float(order_value),
        "order_raw": order_raw,
        "old_cutoff_order_field": cutoff_field,
        "old_cutoff_order_value": float(cutoff_value),
        "old_cutoff_order_raw": cutoff_raw,
        "is_future_after_old_cutoff": bool(is_future),
    }


def main() -> int:
    args = parse_args()
    if not (0.0 < args.train_frac < 1.0):
        raise ValueError("--train_frac must be in (0, 1).")
    if not (0.0 <= args.calib_frac < 1.0):
        raise ValueError("--calib_frac must be in [0, 1).")
    if args.train_frac + args.calib_frac >= 1.0:
        raise ValueError("--train_frac + --calib_frac must leave a non-empty dev fraction.")

    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    datasets = split_csv(args.datasets)
    samples: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    by_dataset: dict[str, Any] = {}

    for dataset in datasets:
        records, _meta = tta.load_timecap_records(dataset, args.timecap_data_root)
        records = chronological_records(records)
        if not records:
            raise RuntimeError(f"No records loaded for {dataset}.")
        train_source = [row for row in records if row.get("split") == "train"]
        val_source = [row for row in records if row.get("split") == "val"]
        test_source = chronological_records([row for row in records if row.get("split") == "test"])
        development_pool = chronological_records([*train_source, *val_source])
        if not development_pool:
            raise RuntimeError(f"No original train/val records loaded for {dataset}.")
        if not test_source:
            raise RuntimeError(f"No original test records loaded for {dataset}.")
        test_cutoff = infer_order(test_source[-1])
        dev_splits = split_development_records(development_pool, args.train_frac, args.calib_frac)
        for protocol_split, split_records in dev_splits.items():
            for record in split_records:
                samples.append(
                    row_without_label(
                        dataset,
                        record,
                        protocol_split,
                        str(record.get("split", "")),
                        test_cutoff,
                        False,
                    )
                )

        for record in test_source:
            samples.append(
                row_without_label(
                    dataset,
                    record,
                    "final_test",
                    str(record.get("split", "")),
                    test_cutoff,
                    False,
                )
            )
        split_ids = {
            split: {str(row.get("sample_id", "")) for row in split_records}
            for split, split_records in {**dev_splits, "final_test": test_source}.items()
        }
        overlap_n = 0
        seen_ids: set[str] = set()
        for ids in split_ids.values():
            overlap_n += len(seen_ids.intersection(ids))
            seen_ids.update(ids)
        status = "ok" if overlap_n == 0 and all(dev_splits.values()) and test_source else "blocked_split_audit"
        audit_row = {
            "dataset": dataset,
            "original_train_n": len(train_source),
            "original_val_n": len(val_source),
            "original_test_n": len(test_source),
            "development_pool_n": len(development_pool),
            "train_n": len(dev_splits["train"]),
            "calib_n": len(dev_splits["calib"]),
            "dev_n": len(dev_splits["dev"]),
            "final_test_n": len(test_source),
            "overlap_n": overlap_n,
            "test_cutoff_order_field": test_cutoff[0],
            "test_cutoff_order_raw": test_cutoff[2],
            "test_cutoff_order_value": test_cutoff[1],
            "status": status,
        }
        audit_rows.append(audit_row)
        by_dataset[dataset] = {
            **audit_row,
            "development_split_counts": {split: len(rows) for split, rows in dev_splits.items()},
            "final_test_policy": "original split=test is preserved and excluded from tuning.",
        }

    blocked = [row for row in audit_rows if row["status"] != "ok"]
    manifest = {
        "protocol": "ttca_strict_original_test_preserved_v1",
        "status": "blocked" if blocked else "ok",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": datasets,
        "timecap_data_root": str(Path(args.timecap_data_root)),
        "future_data_root": str(Path(args.future_data_root)),
        "development_pool_policy": "Only original train/val samples are re-split into train/calib/dev.",
        "development_split_fractions": {
            "train": float(args.train_frac),
            "calib": float(args.calib_frac),
            "dev": float(1.0 - float(args.train_frac) - float(args.calib_frac)),
        },
        "final_test_policy": "Original split=test is preserved as final_test and excluded from calibration, selection, and call-gate tuning.",
        "candidate_space": candidate_space(),
        "candidate_space_hash": stable_hash(candidate_space()),
        "no_peeking_flags": {
            "old_results_diagnostic_only": True,
            "old_test_demoted_to_development": False,
            "original_test_preserved": True,
            "final_test_not_used_for_tuning": True,
            "final_test_from_future_after_old_cutoff": False,
            "manifest_exposes_y_true": False,
            "llm_prediction_files_must_exclude_y_true": True,
            "disallow_js_cap_stream_guard_target_topk": True,
        },
        "by_dataset": by_dataset,
        "samples": samples,
    }
    write_json(run_dir / "strict_split_manifest.json", manifest)
    write_jsonl(run_dir / "strict_split_manifest.samples.jsonl", samples)
    write_csv(run_dir / "strict_split_audit.csv", audit_rows, AUDIT_FIELDS)
    write_text(run_dir / "strict_split_audit.md", markdown_table(audit_rows, AUDIT_FIELDS))
    write_json(run_dir / "future_data_import_schema.json", schema_payload())
    summary = {
        "method": "build_strict_chrono_protocol",
        "status": manifest["status"],
        "reason": None
        if not blocked
        else "Strict split audit failed for at least one dataset.",
        "manifest_path": str(run_dir / "strict_split_manifest.json"),
        "audit_path": str(run_dir / "strict_split_audit.md"),
        "schema_path": str(run_dir / "future_data_import_schema.json"),
        "blocked_datasets": blocked,
        "no_peeking_flags": manifest["no_peeking_flags"],
    }
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True), flush=True)
    return 2 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
