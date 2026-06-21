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
    DATASET_ORDER,
    PAPER_TIMECAP,
    RUNS_ROOT,
    FusionCandidate,
    as_float,
    build_model_bundle,
    evaluate_base_and_tda,
    evaluate_candidate,
    fmt,
    mean,
    markdown_table,
    released_test_llm_tensors,
    stable_hash,
    table2_row,
    write_csv,
    write_json,
)


DEFAULT_OUTPUT_DIR = RUNS_ROOT / "timecap_table2_locked_fusion_final"

DISALLOWED_ARGS = {
    "--k_values",
    "--alpha_values",
    "--temperature_values",
    "--confidence_threshold_values",
    "--offline_llm_fusion_mode",
    "--offline_llm_label_confidence",
    "--llm_beta_values",
    "--js_drift_cap",
    "--js_drift_caps",
    "--stream_js_guard",
    "--topk",
    "--target_topk",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the locked TimeCAP Table-2-style LLM fusion candidate on test. "
            "All tuning knobs must come from locked_fusion_manifest.json."
        )
    )
    parser.add_argument("--locked_manifest", required=True)
    parser.add_argument("--timecap_data_root", default=str(Path(__file__).resolve().parents[4] / "dataset"))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default="locked_fusion_final_qwen_summary_v1")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_batches", type=int, default=None)
    return parser.parse_args()


def guard_argv(argv: list[str]) -> None:
    present = sorted({arg.split("=")[0] for arg in argv if arg.startswith("--")} & DISALLOWED_ARGS)
    if present:
        raise SystemExit(
            "Refusing test-time tuning argument(s): "
            + ", ".join(present)
            + ". Edit the validation lock protocol and create a new locked manifest instead."
        )


def candidate_from_manifest(manifest: dict[str, Any]) -> FusionCandidate:
    config = manifest.get("locked_candidate", {}).get("config")
    if not isinstance(config, dict):
        raise ValueError("locked_manifest is missing locked_candidate.config")
    return FusionCandidate(
        candidate_id=str(config["candidate_id"]),
        label=str(config.get("label", config["candidate_id"])),
        fusion_mode=str(config["offline_llm_fusion_mode"]),
        label_confidence=float(config["offline_llm_label_confidence"]),
        cache_confidence_threshold=float(config["confidence_threshold"]),
        llm_confidence_threshold=float(config["llm_confidence_threshold"]),
        reliable_gate_cache_confidence_threshold=float(config["reliable_gate_cache_confidence_threshold"]),
        cache_update_mode=str(config.get("cache_update_mode", "fixed")),
        base_confidence_threshold=float(config.get("base_confidence_threshold", 1.0)),
        adaptive_power=float(config.get("adaptive_power", 1.0)),
        fallback_source=str(config.get("offline_llm_fallback_source", "tda")),
        note=str(config.get("note", "")),
    )


def paper_row() -> dict[str, str]:
    by_dataset = {
        dataset: {"f1_macro": values[0], "auroc": values[1]}
        for dataset, values in PAPER_TIMECAP.items()
    }
    return table2_row("TimeCAP (paper)", by_dataset)


def prefixed(row: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}{key}": value for key, value in row.items()}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    guard_argv(argv)
    args = parse_args()
    manifest_path = Path(args.locked_manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "locked" or manifest.get("no_test_usage") is not True:
        raise ValueError(f"Invalid locked manifest for final evaluation: {manifest_path}")
    datasets = manifest.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        datasets = DATASET_ORDER
    invalid = [dataset for dataset in datasets if dataset not in DATASET_ORDER]
    if invalid:
        raise ValueError(f"Unknown dataset(s) in locked manifest: {invalid}")
    candidate = candidate_from_manifest(manifest)
    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    result_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    loaded_predictions: dict[str, Any] = {}

    for dataset in datasets:
        bundle = build_model_bundle(
            dataset,
            run_dir=None,
            timecap_data_root=args.timecap_data_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_batches=args.max_batches,
        )
        test_outputs = bundle["outputs"]["test"]
        num_classes = int(test_outputs["logits"].shape[-1])
        llm_probs, llm_confidence, source_probs, source_available, source_confidence, llm_rows, banks = released_test_llm_tensors(
            test_outputs,
            args.timecap_data_root,
            num_classes=num_classes,
            source="incontext",
            incontext_k=5,
        )
        loaded_predictions[dataset] = {name: len(bank) for name, bank in banks.items()}
        base_row, tda_row = evaluate_base_and_tda(test_outputs, bundle["cache"], candidate)
        fused_row = evaluate_candidate(
            test_outputs,
            bundle["cache"],
            llm_probs,
            llm_confidence,
            source_probs,
            source_available,
            source_confidence,
            candidate,
            selection_metric=str(manifest.get("selection_metric", "f1_macro")),
        )
        result_rows.append(
            {
                "dataset": dataset,
                "split": "test",
                "candidate_id": candidate.candidate_id,
                "candidate_label": candidate.label,
                **prefixed(base_row, "base_"),
                **prefixed(tda_row, "tda_"),
                **fused_row,
                "delta_vs_base_f1": as_float(fused_row.get("f1_macro")) - as_float(base_row.get("f1_macro")),
                "delta_vs_tda_f1": as_float(fused_row.get("f1_macro")) - as_float(tda_row.get("f1_macro")),
                "paper_timecap_f1": PAPER_TIMECAP[dataset][0],
                "paper_timecap_auroc": PAPER_TIMECAP[dataset][1],
                "delta_vs_paper_f1": as_float(fused_row.get("f1_macro")) - PAPER_TIMECAP[dataset][0],
                "delta_vs_paper_auroc": as_float(fused_row.get("auroc")) - PAPER_TIMECAP[dataset][1],
            }
        )
        for idx, row in enumerate(llm_rows):
            sample_rows.append(
                {
                    "dataset": dataset,
                    "sample_id": row["sample_id"],
                    "y_true": int(test_outputs["labels"][idx].item()),
                    "encoder_pred": int(torch.argmax(test_outputs["logits"][idx]).item()),
                    "llm_pred": row.get("llm_pred"),
                    "llm_available": row.get("llm_pred") is not None,
                }
            )

    result_fields = [
        "dataset",
        "split",
        "candidate_id",
        "candidate_label",
        "f1_macro",
        "auroc",
        "accuracy",
        "base_f1_macro",
        "base_auroc",
        "tda_f1_macro",
        "tda_auroc",
        "delta_vs_base_f1",
        "delta_vs_tda_f1",
        "paper_timecap_f1",
        "paper_timecap_auroc",
        "delta_vs_paper_f1",
        "delta_vs_paper_auroc",
        "llm_parse_rate",
        "llm_tda_agreement_rate",
        "llm_cache_agreement_rate",
        "reliable_gate_coverage",
        "offline_llm_fusion_mode",
        "offline_llm_label_confidence",
        "llm_confidence_threshold",
        "reliable_gate_cache_confidence_threshold",
    ]
    write_csv(run_dir / "locked_test_metrics.csv", result_rows, result_fields)
    write_csv(
        run_dir / "test_llm_trace_join.csv",
        sample_rows,
        ["dataset", "sample_id", "y_true", "encoder_pred", "llm_pred", "llm_available"],
    )

    by_dataset = {row["dataset"]: row for row in result_rows}
    base_by_dataset = {
        row["dataset"]: {"f1_macro": row.get("base_f1_macro"), "auroc": row.get("base_auroc")}
        for row in result_rows
    }
    tda_by_dataset = {
        row["dataset"]: {"f1_macro": row.get("tda_f1_macro"), "auroc": row.get("tda_auroc")}
        for row in result_rows
    }
    table_rows = [
        paper_row(),
        table2_row("Raw encoder", base_by_dataset),
        table2_row("Val-locked TDA", tda_by_dataset),
        table2_row(f"Val-locked LLM fusion ({candidate.candidate_id})", by_dataset),
    ]
    table_fields = ["Method", "NY", "SF", "HS", "SP", "NK", "MT", "TP", "Avg."]
    final_mean_f1 = mean([as_float(row.get("f1_macro")) for row in result_rows])
    final_mean_auroc = mean([as_float(row.get("auroc")) for row in result_rows])
    paper_mean_f1 = mean([PAPER_TIMECAP[dataset][0] for dataset in datasets])
    paper_mean_auroc = mean([PAPER_TIMECAP[dataset][1] for dataset in datasets])
    report = "# TimeCAP Table 2 Locked LLM Fusion Final\n\n"
    report += (
        "This test run consumed only `locked_fusion_manifest.json` for candidate selection. "
        "No threshold/grid/fusion parameters were accepted on the final command line.\n\n"
    )
    report += "## Table\n\n"
    report += markdown_table(table_rows, table_fields)
    report += "\n## Summary\n\n"
    report += markdown_table(
        [
            {
                "metric": "F1",
                "locked": fmt(final_mean_f1),
                "paper_timecap": fmt(paper_mean_f1),
                "delta": fmt(None if final_mean_f1 is None or paper_mean_f1 is None else final_mean_f1 - paper_mean_f1),
            },
            {
                "metric": "AUROC",
                "locked": fmt(final_mean_auroc),
                "paper_timecap": fmt(paper_mean_auroc),
                "delta": fmt(None if final_mean_auroc is None or paper_mean_auroc is None else final_mean_auroc - paper_mean_auroc),
            },
        ],
        ["metric", "locked", "paper_timecap", "delta"],
    )
    report += "\n## Per-Dataset Metrics\n\n"
    report += markdown_table(
        [
            {
                **row,
                "f1_macro": fmt(row.get("f1_macro")),
                "auroc": fmt(row.get("auroc")),
                "delta_vs_paper_f1": fmt(row.get("delta_vs_paper_f1")),
                "delta_vs_paper_auroc": fmt(row.get("delta_vs_paper_auroc")),
            }
            for row in result_rows
        ],
        [
            "dataset",
            "candidate_id",
            "f1_macro",
            "auroc",
            "delta_vs_paper_f1",
            "delta_vs_paper_auroc",
            "llm_parse_rate",
            "reliable_gate_coverage",
        ],
    )
    (run_dir / "locked_final_report.md").write_text(report, encoding="utf-8")

    decision_trace_hash = stable_hash(
        [
            {
                "dataset": row["dataset"],
                "sample_id": row["sample_id"],
                "encoder_pred": row["encoder_pred"],
                "llm_pred": row["llm_pred"],
            }
            for row in sample_rows
        ]
    )
    summary = {
        "method": "timecap_table2_locked_llm_fusion_final",
        "status": "completed",
        "protocol_scope": "timecap_table2_original_split_val_locked",
        "run_dir": str(run_dir),
        "locked_manifest": str(manifest_path),
        "locked_manifest_sha256": stable_hash(manifest),
        "candidate_id": candidate.candidate_id,
        "mean_f1_macro": final_mean_f1,
        "mean_auroc": final_mean_auroc,
        "paper_timecap_mean_f1_macro": paper_mean_f1,
        "paper_timecap_mean_auroc": paper_mean_auroc,
        "delta_vs_paper_f1_macro": None if final_mean_f1 is None else final_mean_f1 - paper_mean_f1,
        "delta_vs_paper_auroc": None if final_mean_auroc is None else final_mean_auroc - paper_mean_auroc,
        "loaded_predictions": loaded_predictions,
        "decision_trace_sha256": decision_trace_hash,
        "no_test_time_tuning": True,
    }
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
