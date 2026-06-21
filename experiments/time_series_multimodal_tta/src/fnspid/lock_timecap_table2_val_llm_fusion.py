from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

FNSPID_ROOT = Path(__file__).resolve().parent
SRC_ROOT = FNSPID_ROOT.parent
if str(FNSPID_ROOT) not in sys.path:
    sys.path.insert(0, str(FNSPID_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from timecap_table2_locked_fusion_common import (  # noqa: E402
    AUDIT_DIR,
    DATASET_ORDER,
    RUNS_ROOT,
    as_float,
    build_model_bundle,
    candidate_space,
    candidate_space_payload,
    evaluate_base_and_tda,
    evaluate_candidate,
    fmt,
    load_val_llm_rows,
    llm_rows_to_tensors,
    markdown_table,
    mean,
    stable_hash,
    table2_row,
    write_csv,
    write_json,
)


DEFAULT_OUTPUT_DIR = RUNS_ROOT / "timecap_table2_val_locked_fusion"
DEFAULT_VAL_LLM_ROOT = RUNS_ROOT / "timecap_table2_val_llm_qwen_summary_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Lock a TimeCAP Table-2-style LLM fusion candidate using validation-only "
            "LLM predictions. Test predictions and test labels are never read here."
        )
    )
    parser.add_argument(
        "--datasets",
        default=",".join(DATASET_ORDER),
        help="Comma-separated dataset list. Defaults to all 7 TimeCAP datasets.",
    )
    parser.add_argument("--timecap_data_root", default=str(Path(__file__).resolve().parents[4] / "dataset"))
    parser.add_argument("--val_llm_root", default=str(DEFAULT_VAL_LLM_ROOT))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default="val_locked_fusion_qwen_summary_v1")
    parser.add_argument("--include_extended_candidates", action="store_true", default=False)
    parser.add_argument("--selection_metric", choices=["f1_macro", "accuracy", "auroc"], default="f1_macro")
    parser.add_argument(
        "--min_parse_rate",
        type=float,
        default=0.95,
        help="Minimum validation LLM parse coverage required per dataset before locking.",
    )
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument(
        "--allow_run_dir_val_trace",
        action="store_true",
        default=False,
        help=(
            "Fallback to legacy <run_dir>/offline_llm_incontext_val.jsonl when "
            "--val_llm_root does not contain a dataset trace. The same parse-rate "
            "guard still applies."
        ),
    )
    return parser.parse_args()


def dataset_list(value: str) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    invalid = [item for item in items if item not in DATASET_ORDER]
    if invalid:
        raise ValueError(f"Unknown dataset(s): {invalid}")
    return items


def val_trace_path(val_llm_root: Path, dataset: str, run_dir: Path, allow_run_dir_val_trace: bool) -> Path:
    preferred = val_llm_root / dataset / "offline_llm_incontext_val.jsonl"
    if preferred.exists():
        return preferred
    if allow_run_dir_val_trace:
        legacy = run_dir / "offline_llm_incontext_val.jsonl"
        if legacy.exists():
            return legacy
    return preferred


def row_prefix(row: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}{key}": value for key, value in row.items()}


def selection_rows(candidate_rows: list[dict[str, Any]], datasets: list[str]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in candidate_rows:
        grouped.setdefault(str(row["candidate_id"]), {})[str(row["dataset"])] = row
    out: list[dict[str, Any]] = []
    for candidate_id, by_dataset in sorted(grouped.items()):
        if any(dataset not in by_dataset for dataset in datasets):
            continue
        f1_values = [as_float(by_dataset[dataset].get("f1_macro")) for dataset in datasets]
        auroc_values = [as_float(by_dataset[dataset].get("auroc")) for dataset in datasets]
        update_values = [as_float(by_dataset[dataset].get("reliable_gate_coverage")) for dataset in datasets]
        parse_values = [as_float(by_dataset[dataset].get("llm_parse_rate")) for dataset in datasets]
        out.append(
            {
                "candidate_id": candidate_id,
                "candidate_label": by_dataset[datasets[0]].get("candidate_label"),
                "coverage_n": len(by_dataset),
                "mean_val_f1": mean(f1_values),
                "mean_val_auroc": mean(auroc_values),
                "mean_reliable_gate_coverage": mean(update_values),
                "mean_parse_rate": mean(parse_values),
            }
        )
    return sorted(
        out,
        key=lambda row: (
            -(as_float(row.get("mean_val_f1")) or float("-inf")),
            -(as_float(row.get("mean_val_auroc")) or float("-inf")),
            as_float(row.get("mean_reliable_gate_coverage")) or float("inf"),
            str(row.get("candidate_id")),
        ),
    )


def write_blocked(run_dir: Path, payload: dict[str, Any]) -> int:
    payload = {"status": "blocked", **payload}
    write_json(run_dir / "summary.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    return 2


def main() -> int:
    args = parse_args()
    datasets = dataset_list(args.datasets)
    output_root = Path(args.output_dir)
    run_dir = output_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    val_llm_root = Path(args.val_llm_root)
    candidates = candidate_space(include_extended=args.include_extended_candidates)
    candidate_payload = candidate_space_payload(candidates)

    candidate_rows: list[dict[str, Any]] = []
    base_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    trace_manifests: dict[str, Any] = {}

    for dataset in datasets:
        bundle = build_model_bundle(
            dataset,
            run_dir=None,
            timecap_data_root=args.timecap_data_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_batches=args.max_batches,
        )
        val_outputs = bundle["outputs"]["val"]
        num_classes = int(val_outputs["logits"].shape[-1])
        trace_path = val_trace_path(
            val_llm_root,
            dataset,
            bundle["run_dir"],
            args.allow_run_dir_val_trace,
        )
        try:
            rows = load_val_llm_rows(trace_path, dataset)
            llm_probs, llm_confidence, source_probs, source_available, source_confidence, joined = llm_rows_to_tensors(
                rows,
                val_outputs,
                num_classes,
            )
        except Exception as exc:
            blocked.append({"dataset": dataset, "reason": str(exc), "trace": str(trace_path)})
            continue

        parse_rate = float((llm_probs.sum(dim=-1) > 0).float().mean().item())
        joined_rate = float(sum(1 for row in joined if row["has_row"]) / max(1, len(joined)))
        coverage_row = {
            "dataset": dataset,
            "trace": str(trace_path),
            "val_n": int(len(val_outputs["sample_ids"])),
            "trace_rows": int(len(rows)),
            "joined_rate": joined_rate,
            "parse_rate": parse_rate,
            "min_parse_rate": float(args.min_parse_rate),
            "status": "ok" if parse_rate >= float(args.min_parse_rate) else "blocked",
            "run_dir": str(bundle["run_dir"]),
            "checkpoint": str(bundle["checkpoint_path"]),
        }
        coverage_rows.append(coverage_row)
        manifest_path = trace_path.with_suffix(".manifest.json")
        if manifest_path.exists():
            try:
                trace_manifests[dataset] = json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                trace_manifests[dataset] = {"manifest_error": "invalid_json", "path": str(manifest_path)}
        if parse_rate < float(args.min_parse_rate):
            blocked.append(
                {
                    "dataset": dataset,
                    "reason": f"validation LLM parse_rate {parse_rate:.4f} < min_parse_rate {args.min_parse_rate:.4f}",
                    "trace": str(trace_path),
                }
            )
            continue

        base, tda = evaluate_base_and_tda(val_outputs, bundle["cache"])
        base_rows.append({"dataset": dataset, **row_prefix(base, "base_"), **row_prefix(tda, "tda_")})
        for candidate in candidates:
            row = evaluate_candidate(
                val_outputs,
                bundle["cache"],
                llm_probs,
                llm_confidence,
                source_probs,
                source_available,
                source_confidence,
                candidate,
                selection_metric=args.selection_metric,
            )
            candidate_rows.append(
                {
                    "dataset": dataset,
                    "split": "val",
                    **row,
                    "val_trace": str(trace_path),
                }
            )

    coverage_fields = [
        "dataset",
        "status",
        "val_n",
        "trace_rows",
        "joined_rate",
        "parse_rate",
        "min_parse_rate",
        "trace",
        "run_dir",
    ]
    write_csv(run_dir / "val_llm_coverage.csv", coverage_rows, coverage_fields)

    if blocked:
        md = "# TimeCAP Table 2 Validation LLM Fusion Lock\n\n"
        md += "Status: **blocked**. At least one validation LLM trace is missing or below coverage.\n\n"
        md += markdown_table(coverage_rows, coverage_fields)
        (run_dir / "locked_fusion_report.md").write_text(md, encoding="utf-8")
        return write_blocked(
            run_dir,
            {
                "method": "timecap_table2_val_llm_fusion_lock",
                "reason": "validation LLM predictions are incomplete",
                "blocked": blocked,
                "coverage_csv": str(run_dir / "val_llm_coverage.csv"),
                "candidate_space": candidate_payload,
                "no_test_usage": True,
                "test_labels_read": False,
                "test_predictions_read": False,
            },
        )

    selection = selection_rows(candidate_rows, datasets)
    if not selection:
        return write_blocked(
            run_dir,
            {
                "method": "timecap_table2_val_llm_fusion_lock",
                "reason": "no candidate has full validation coverage",
                "candidate_space": candidate_payload,
                "no_test_usage": True,
            },
        )
    locked = selection[0]
    locked_candidate = next(candidate for candidate in candidates if candidate.candidate_id == locked["candidate_id"])
    locked_manifest = {
        "method": "timecap_table2_val_llm_fusion_lock",
        "status": "locked",
        "protocol_scope": "timecap_table2_original_split_val_locked",
        "datasets": datasets,
        "selection_split": "val",
        "final_eval_split": "test",
        "selection_metric": args.selection_metric,
        "selection_rule": (
            "Select one global candidate by highest 7-dataset validation macro-F1; "
            "tie-break by validation AUROC, lower reliable gate coverage, then candidate id."
        ),
        "locked_candidate": {
            **locked,
            "config": locked_candidate.config(),
        },
        "candidate_space": candidate_payload,
        "trace_manifests": trace_manifests,
        "no_test_usage": True,
        "test_labels_read": False,
        "test_predictions_read": False,
        "disallowed": {
            "js_cap": False,
            "stream_js_guard": False,
            "target_topk": False,
            "full_test_batch_statistics": False,
            "source_test_labels": False,
        },
    }
    locked_manifest["manifest_sha256"] = stable_hash(locked_manifest)
    write_json(run_dir / "locked_fusion_manifest.json", locked_manifest)

    candidate_fields = [
        "dataset",
        "split",
        "candidate_id",
        "candidate_label",
        "f1_macro",
        "auroc",
        "accuracy",
        "llm_parse_rate",
        "llm_tda_agreement_rate",
        "llm_cache_agreement_rate",
        "reliable_gate_coverage",
        "offline_llm_fusion_mode",
        "offline_llm_label_confidence",
        "llm_confidence_threshold",
        "reliable_gate_cache_confidence_threshold",
        "cache_coverage",
        "val_trace",
    ]
    write_csv(run_dir / "val_candidate_metrics.csv", candidate_rows, candidate_fields)
    selection_fields = [
        "candidate_id",
        "candidate_label",
        "coverage_n",
        "mean_val_f1",
        "mean_val_auroc",
        "mean_reliable_gate_coverage",
        "mean_parse_rate",
    ]
    write_csv(run_dir / "val_candidate_selection.csv", selection, selection_fields)
    write_csv(
        run_dir / "val_base_tda_metrics.csv",
        base_rows,
        ["dataset", "base_f1_macro", "base_auroc", "base_accuracy", "tda_f1_macro", "tda_auroc", "tda_accuracy"],
    )

    by_dataset = {
        row["dataset"]: row
        for row in candidate_rows
        if row["candidate_id"] == locked_candidate.candidate_id
    }
    table_rows = [
        table2_row("Locked val-selected fusion", by_dataset),
    ]
    report = "# TimeCAP Table 2 Validation LLM Fusion Lock\n\n"
    report += "Status: **locked**. No test predictions or labels were read by this script.\n\n"
    report += "## Locked Candidate\n\n"
    report += markdown_table([{key: fmt(value) if isinstance(value, float) else value for key, value in locked.items()}], selection_fields)
    report += "\n## Validation Table\n\n"
    report += markdown_table(table_rows, ["Method", "NY", "SF", "HS", "SP", "NK", "MT", "TP", "Avg."])
    report += "\n## Candidate Ranking\n\n"
    ranking_rows = [
        {
            **row,
            "mean_val_f1": fmt(row.get("mean_val_f1")),
            "mean_val_auroc": fmt(row.get("mean_val_auroc")),
            "mean_reliable_gate_coverage": fmt(row.get("mean_reliable_gate_coverage")),
            "mean_parse_rate": fmt(row.get("mean_parse_rate")),
        }
        for row in selection
    ]
    report += markdown_table(ranking_rows, selection_fields)
    report += "\n## Validation LLM Coverage\n\n"
    report += markdown_table(coverage_rows, coverage_fields)
    (run_dir / "locked_fusion_report.md").write_text(report, encoding="utf-8")

    summary = {
        "method": "timecap_table2_val_llm_fusion_lock",
        "status": "locked",
        "run_dir": str(run_dir),
        "locked_manifest": str(run_dir / "locked_fusion_manifest.json"),
        "locked_candidate": locked_manifest["locked_candidate"],
        "candidate_space_sha256": candidate_payload["candidate_space_sha256"],
        "no_test_usage": True,
    }
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
