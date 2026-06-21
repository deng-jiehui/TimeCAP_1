from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

FNSPID_ROOT = Path(__file__).resolve().parent
SRC_ROOT = FNSPID_ROOT.parent
if str(FNSPID_ROOT) not in sys.path:
    sys.path.insert(0, str(FNSPID_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import ttt_structured_only as tta  # noqa: E402
from run_collaboration_router_lodo_gate import probability_margin, safe_entropy, target_single_metrics  # noqa: E402
from run_collaboration_router_oracle import as_numpy, value_delta  # noqa: E402
from run_conflict_reflection_pilot import (  # noqa: E402
    DATASET_RUN_DIRS,
    DEFAULT_RUNS_ROOT,
    REPO_ROOT,
    class_names_for_dataset,
    make_tta_args,
    resolve_device,
)
from run_ttca_sparse_call_gate import call_scores, coarse_source_scores_no_target_llm, conflict_mask  # noqa: E402
from run_ttca_sparse_gate import evaluate_sparse_policy, lookup_calibration_scores  # noqa: E402
from strict_ttca_protocol import (  # noqa: E402
    DISALLOWED_MAIN_PROTOCOL_TERMS,
    STRICT_ENCODER_RUN_DIRS,
    json_safe,
    load_future_records,
    load_manifest,
    load_prediction_banks,
    manifest_hash,
    manifest_rows,
    markdown_table,
    protocol_records_for_loader,
    split_csv,
    stable_hash,
    validate_prediction_file_splits,
    validate_prediction_files_against_manifest,
    write_csv,
    write_json,
    write_jsonl,
    write_text,
)


DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_fnspid_structured"
    / "ttca_strict_locked_final"
)
DEFAULT_FUTURE_DATA_ROOT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "strict_ttca_future_import"
)

TABLE_FIELDS = [
    "dataset",
    "budget_key",
    "candidate_id",
    "n",
    "call_gate_mode",
    "call_scorer",
    "call_budget",
    "task_type_binary_threshold",
    "task_type_multi_threshold",
    "resolved_adoption_threshold",
    "source_call_threshold",
    "called_n",
    "called_rate",
    "selected_switch_n",
    "selected_switch_rate",
    "encoder_f1",
    "llm_f1",
    "selected_f1",
    "selected_delta_vs_encoder_f1",
    "selected_delta_vs_llm_f1",
    "selected_acc",
    "selected_auroc",
    "selected_correct_switches",
    "selected_harmful_switches",
    "selected_neutral_switches",
    "conflict_n",
    "conflict_ratio",
]

SAMPLE_FIELDS = [
    "dataset",
    "sample_id",
    "budget_key",
    "candidate_id",
    "called_llm",
    "selected_switch",
    "call_score",
    "source_gain",
    "source_precision",
    "y_true",
    "encoder_pred",
    "llm_pred",
    "selected_pred",
    "selected_correct",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Strict locked TTCA final evaluator. It refuses tuning knobs and can only "
            "consume strict_split_manifest.json, locked_hparams.json, and final_test "
            "LLM predictions."
        )
    )
    parser.add_argument(
        "--datasets",
        default="finance_sp500,finance_nikkei,weather_ny,weather_sf,weather_hs,healthcare_positive,healthcare_mortality",
    )
    parser.add_argument("--runs_root", default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default="ttca_strict_locked_final")
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--future_data_root", default=str(DEFAULT_FUTURE_DATA_ROOT))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--strict_manifest", required=True)
    parser.add_argument("--locked_hparams", required=True)
    parser.add_argument("--final_llm_predictions", default="")
    parser.add_argument(
        "--final_call_plan",
        required=True,
        help="called_sample_ids_by_budget_dataset.json from run_ttca_strict_final_call_plan.py.",
    )
    parser.add_argument("--write_all_samples", action="store_true", default=False)
    return parser.parse_args()


def write_blocker(run_dir: Path, args: argparse.Namespace, reason: str, extra: dict[str, Any] | None = None) -> int:
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": "ttca_strict_locked_final",
        "status": "blocked",
        "reason": reason,
        "uses_tuning_parameters": False,
        "uses_final_labels_for_adaptation": False,
        "uses_full_target_test_distribution": False,
        "run_dir": str(run_dir),
        "args": vars(args),
    }
    if extra:
        summary.update(extra)
    write_json(run_dir / "summary.json", json_safe(summary))
    print(json.dumps(json_safe(summary), ensure_ascii=True, indent=2, sort_keys=True), flush=True)
    return 2


def base_records_by_id(dataset: str, data_root: str) -> dict[str, dict[str, Any]]:
    records, _meta = tta.load_timecap_records(dataset, data_root)
    return {str(row.get("sample_id", "")): row for row in records}


def all_records_by_id(dataset: str, timecap_data_root: str, future_data_root: str) -> dict[str, dict[str, Any]]:
    records = base_records_by_id(dataset, timecap_data_root)
    for row in load_future_records(Path(future_data_root), dataset):
        records[str(row.get("sample_id", ""))] = row
    return records


def restrict_banks_to_ids(
    banks: dict[str, dict[str, int]],
    allowed_ids: set[str],
) -> dict[str, dict[str, int]]:
    return {
        name: {sample_id: pred for sample_id, pred in bank.items() if sample_id in allowed_ids}
        for name, bank in banks.items()
    }


def build_final_bundle(
    dataset_name: str,
    dataset_run_dir: Path,
    timecap_data_root: str,
    future_data_root: str,
    device_arg: str,
    manifest: dict[str, Any],
    strict_manifest_sha256: str,
    final_banks: dict[str, dict[str, int]],
    allowed_llm_ids: set[str],
) -> dict[str, Any]:
    summary = tta.load_train_summary(dataset_run_dir)
    strict_info = summary.get("strict_protocol", {}) if isinstance(summary.get("strict_protocol"), dict) else {}
    if strict_info.get("enabled") is not True:
        raise RuntimeError(f"{dataset_name} encoder run is not a strict-manifest-trained run: {dataset_run_dir}")
    if strict_info.get("dataset") != dataset_name:
        raise RuntimeError(
            f"{dataset_name} encoder summary dataset mismatch: {strict_info.get('dataset')!r} in {dataset_run_dir}"
        )
    if strict_info.get("strict_manifest_sha256") != strict_manifest_sha256:
        raise RuntimeError(f"{dataset_name} encoder run was not trained from this strict manifest: {dataset_run_dir}")
    model_cfg = summary.get("model", {})
    dataset_meta = tta.timecap_dataset_metadata(dataset_name)
    class_names = class_names_for_dataset(dataset_name, summary)
    num_classes = len(class_names)
    price_features = tta.parse_price_features(
        ",".join(model_cfg.get("price_features", [])) if model_cfg.get("price_features") else "all",
        valid_features=dataset_meta["price_features"],
    )
    records_by_id = all_records_by_id(dataset_name, timecap_data_root, future_data_root)
    records = protocol_records_for_loader(
        records_by_id,
        manifest,
        dataset_name,
        {"train": "train", "calib": "val", "final_test": "test"},
    )
    final_ids = {str(row["sample_id"]) for row in manifest_rows(manifest, dataset_name, "final_test")}
    if not final_ids:
        raise RuntimeError(f"{dataset_name} has no final_test rows in strict manifest.")
    if not all(sample_id in records_by_id for sample_id in final_ids):
        missing = sorted(sample_id for sample_id in final_ids if sample_id not in records_by_id)
        raise RuntimeError(f"{dataset_name} final_test records are missing from local data: {missing[:5]}")

    summary_bank, summary_dim, _ = tta.load_summary_text_embedding_bank(
        str(tta.DEFAULT_SUMMARY_EMBEDDINGS)
        if summary.get("summary_text_mode", "none") != "none"
        else None
    )
    model_args = tta.model_args_from_summary(summary)
    if summary_dim:
        model_args.summary_text_embedding_dim = summary_dim
    event_context_bank, event_context_dim, _ = tta.event_context_bank_for_dataset(
        str(tta.DEFAULT_FINANCE_EVENT_CONTEXT_PATH)
        if model_args.event_context_mode != "none" or summary.get("event_context_mode", "none") != "none"
        else None
    )
    if event_context_dim:
        model_args.event_context_dim = event_context_dim
    top_k = len(records[0]["evidence_state"]["evidence"])
    datasets = tta.build_datasets(
        records,
        top_k,
        price_features,
        summary_text_embeddings=summary_bank,
        summary_text_dim=summary_dim,
        event_context_features=event_context_bank,
        event_context_dim=event_context_dim,
        class_names=class_names,
    )
    loader_args = make_tta_args(dataset_run_dir, timecap_data_root)
    loaders = {
        "train": tta.make_loader(datasets["train"], loader_args),
        "val": tta.make_loader(datasets["val"], loader_args),
        "test": tta.make_loader(datasets["test"], loader_args),
    }
    device = resolve_device(device_arg)
    model, _loaded_args, _checkpoint_path = tta.load_model(
        dataset_run_dir,
        None,
        summary
        | {
            "class_names": list(class_names),
            "model": {
                **summary.get("model", {}),
                "summary_text_embedding_dim": model_args.summary_text_embedding_dim,
                "event_context_mode": model_args.event_context_mode,
                "event_context_dim": event_context_dim,
                "num_classes": num_classes,
            },
        },
        top_k=top_k,
        num_price_features=len(price_features),
        device=device,
    )
    calib_outputs = tta.collect_outputs(model, loaders["val"], device, None)
    final_outputs = tta.collect_outputs(model, loaders["test"], device, None)
    calib_outputs, final_outputs, static_base_stage, _context = tta.apply_static_evidence_context_base(
        model,
        loaders,
        dataset_name,
        calib_outputs,
        final_outputs,
        loader_args,
        device,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    arrays = arrays_from_outputs(final_outputs, restrict_banks_to_ids(final_banks, allowed_llm_ids), num_classes)
    return {
        "dataset": dataset_name,
        "class_names": tuple(class_names),
        "num_classes": num_classes,
        "arrays": arrays,
        "static_base_stage": static_base_stage,
    }


def arrays_from_outputs(outputs: dict[str, Any], llm_banks: dict[str, dict[str, int]], num_classes: int) -> dict[str, Any]:
    source_names, source_probs, source_available, source_confidence, _source_rows = tta.offline_llm_source_probs(
        outputs,
        llm_banks,
        num_classes=num_classes,
    )
    llm_probs, llm_coverage, llm_confidence = tta.aggregate_offline_llm_sources(
        source_probs,
        source_available,
        source_confidence,
        torch.ones(len(source_names), dtype=torch.float32),
    )
    base_probs = torch.softmax(outputs["logits"], dim=-1)
    probs_np = as_numpy(base_probs).astype(float)
    llm_np = as_numpy(llm_probs).astype(float)
    return {
        "sample_ids": [str(item) for item in outputs["sample_ids"]],
        "y_true": as_numpy(outputs["labels"]).astype(int),
        "encoder_probs": probs_np,
        "encoder_pred": as_numpy(base_probs.argmax(dim=-1)).astype(int),
        "encoder_confidence": as_numpy(base_probs.max(dim=-1).values).astype(float),
        "encoder_entropy": safe_entropy(probs_np),
        "encoder_margin": probability_margin(probs_np),
        "llm_probs": llm_np,
        "llm_pred": as_numpy(llm_probs.argmax(dim=-1)).astype(int),
        "llm_confidence": as_numpy(llm_confidence).astype(float),
        "llm_entropy": safe_entropy(llm_np),
        "llm_margin": probability_margin(llm_np),
        "llm_covered": as_numpy(llm_coverage).astype(float) > 0,
    }


def selected_probability_matrix(arrays: dict[str, Any], selected: np.ndarray) -> np.ndarray:
    probs = np.asarray(arrays["encoder_probs"], dtype=float).copy()
    probs[selected] = np.asarray(arrays["llm_probs"], dtype=float)[selected]
    return probs


def auroc_or_none(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> float | None:
    try:
        if int(num_classes) == 2:
            return float(roc_auc_score(y_true, probs[:, 1]))
        return float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        return None


def evaluate_budget(
    dataset: str,
    final_bundle: dict[str, Any],
    budget_key_value: str,
    locked_budget: dict[str, Any],
    write_all_samples: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    candidate = locked_budget
    arrays = final_bundle["arrays"]
    calibration_packet = locked_budget.get("per_dataset_calibration", {}).get(dataset)
    if not calibration_packet:
        raise RuntimeError(f"locked_hparams lacks per-dataset calibration for {dataset} budget {budget_key_value}.")
    calibration = calibration_packet["calibration"]
    default_expert = str(calibration_packet.get("default_expert", "encoder"))
    if default_expert != "encoder":
        raise ValueError("Strict final v1 supports encoder as the locked default expert only.")
    source_gain, source_precision, _used_levels, _used_keys = lookup_calibration_scores(
        arrays,
        default_expert,
        calibration,
    )
    coarse_gain, coarse_precision, _coarse_keys = coarse_source_scores_no_target_llm(arrays, calibration)
    scores, eligible = call_scores(arrays, str(candidate["call_scorer"]), coarse_gain, coarse_precision)
    threshold = calibration_packet.get("source_call_threshold")
    if float(candidate["call_budget"]) >= 1.0:
        called = np.ones(scores.shape[0], dtype=bool)
    else:
        called = np.zeros(scores.shape[0], dtype=bool) if threshold is None else eligible & (scores >= float(threshold))
    missing_called = [arrays["sample_ids"][idx] for idx in np.flatnonzero(called & ~arrays["llm_covered"])]
    conflict = conflict_mask(arrays)
    resolved_threshold = (
        float(candidate["task_type_binary_threshold"])
        if final_bundle["num_classes"] == 2
        else float(candidate["task_type_multi_threshold"])
    )
    selected = called & conflict & (source_precision >= resolved_threshold) & (source_gain > 0.0)
    evaluation = evaluate_sparse_policy(final_bundle, default_expert, selected)
    single = target_single_metrics(final_bundle)
    encoder_f1 = single["encoder"]["f1_macro"]
    llm_f1 = single["llm"]["f1_macro"]
    selected_f1 = evaluation["metrics"]["f1_macro"]
    selected_probs = selected_probability_matrix(arrays, selected)
    row = {
        "dataset": dataset,
        "budget_key": budget_key_value,
        "candidate_id": candidate["candidate_id"],
        "n": int(arrays["y_true"].shape[0]),
        "call_gate_mode": candidate["call_gate_mode"],
        "call_scorer": candidate["call_scorer"],
        "call_budget": float(candidate["call_budget"]),
        "task_type_binary_threshold": float(candidate["task_type_binary_threshold"]),
        "task_type_multi_threshold": float(candidate["task_type_multi_threshold"]),
        "resolved_adoption_threshold": resolved_threshold,
        "source_call_threshold": threshold,
        "called_n": int(called.sum()),
        "called_rate": float(called.mean()) if called.size else 0.0,
        "selected_switch_n": int(evaluation["switch_n"]),
        "selected_switch_rate": evaluation["switch_rate"],
        "encoder_f1": encoder_f1,
        "llm_f1": llm_f1,
        "selected_f1": selected_f1,
        "selected_delta_vs_encoder_f1": value_delta(selected_f1, encoder_f1),
        "selected_delta_vs_llm_f1": value_delta(selected_f1, llm_f1),
        "selected_acc": evaluation["metrics"]["accuracy"],
        "selected_auroc": auroc_or_none(arrays["y_true"], selected_probs, final_bundle["num_classes"]),
        "selected_correct_switches": evaluation["correct_switches"],
        "selected_harmful_switches": evaluation["harmful_switches"],
        "selected_neutral_switches": evaluation["neutral_switches"],
        "conflict_n": int(conflict.sum()),
        "conflict_ratio": float(conflict.mean()) if conflict.size else 0.0,
    }
    sample_indices = np.arange(arrays["y_true"].shape[0]) if write_all_samples else np.flatnonzero(selected)
    sample_rows = []
    for idx in sample_indices:
        sample_rows.append(
            {
                "dataset": dataset,
                "sample_id": arrays["sample_ids"][idx],
                "budget_key": budget_key_value,
                "candidate_id": candidate["candidate_id"],
                "called_llm": bool(called[idx]),
                "selected_switch": bool(selected[idx]),
                "call_score": float(scores[idx]),
                "source_gain": float(source_gain[idx]),
                "source_precision": float(source_precision[idx]),
                "y_true": int(arrays["y_true"][idx]),
                "encoder_pred": int(arrays["encoder_pred"][idx]),
                "llm_pred": int(arrays["llm_pred"][idx]) if bool(arrays["llm_covered"][idx]) else None,
                "selected_pred": int(evaluation["pred"][idx]),
                "selected_correct": bool(int(evaluation["pred"][idx]) == int(arrays["y_true"][idx])),
            }
        )
    return row, sample_rows, missing_called


def forbidden_cli_args(argv: list[str]) -> list[str]:
    forbidden = []
    for arg in argv:
        if not arg.startswith("--"):
            continue
        name = arg.split("=", 1)[0].lstrip("-")
        if name in {
            "call_budgets",
            "call_budget",
            "task_type_thresholds",
            "precision_thresholds",
            "js_drift_caps",
            "js_drift_cap_triggers",
            "call_gate_modes",
            "call_scorers",
            "n_bins",
            "min_bucket_n",
            "smoothing",
            "selection_metric",
        }:
            forbidden.append(arg)
    return forbidden


def main() -> int:
    forbidden = forbidden_cli_args(sys.argv[1:])
    if forbidden:
        raise ValueError(f"Locked final refuses tuning arguments: {forbidden}")
    args = parse_args()
    run_dir = Path(args.output_dir) / args.run_name
    manifest_path = Path(args.strict_manifest)
    locked_path = Path(args.locked_hparams)
    manifest = load_manifest(manifest_path)
    if manifest.get("status") != "ok":
        return write_blocker(
            run_dir,
            args,
            "Strict manifest is blocked; split audit is not clean.",
            {"strict_manifest_status": manifest.get("status")},
        )
    if not locked_path.exists():
        return write_blocker(
            run_dir,
            args,
            "Locked final requires locked_hparams.json from strict dev tuning.",
            {"locked_hparams": str(locked_path)},
        )
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    if locked.get("protocol") != "ttca_strict_locked_hparams_v1":
        raise ValueError("Unexpected locked_hparams protocol.")
    if locked.get("strict_manifest_sha256") != manifest_hash(manifest_path):
        raise ValueError("locked_hparams was not generated from this strict manifest.")
    if locked.get("candidate_space_hash") != manifest.get("candidate_space_hash"):
        raise ValueError("Locked hparams candidate-space hash does not match manifest.")
    active_flags = locked.get("no_peeking_flags", {})
    blocked_active_flags = [
        key for key, value in active_flags.items()
        if key in {"uses_target_topk", "uses_js_cap", "uses_stream_js_guard", "uses_full_target_distribution"}
        and bool(value)
    ]
    if blocked_active_flags:
        raise ValueError(f"Locked hparams activate disallowed strict-main behavior: {blocked_active_flags}")
    datasets = split_csv(args.datasets)
    if set(datasets) != set(manifest.get("datasets", [])):
        raise ValueError("Final datasets must match strict manifest datasets exactly.")
    final_paths = [Path(path) for path in split_csv(args.final_llm_predictions)]
    if not final_paths:
        return write_blocker(run_dir, args, "Final evaluation requires final_test-only LLM predictions.")
    call_plan_path = Path(args.final_call_plan)
    if not call_plan_path.exists():
        return write_blocker(
            run_dir,
            args,
            "Final evaluation requires a locked final call plan.",
            {"final_call_plan": str(call_plan_path)},
        )
    call_plan = json.loads(call_plan_path.read_text(encoding="utf-8"))
    validate_prediction_file_splits(final_paths, {"final_test"})
    validate_prediction_files_against_manifest(final_paths, manifest, {"final_test"})
    final_banks = load_prediction_banks(final_paths)

    table_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    missing_called_by_budget: dict[str, dict[str, list[str]]] = {}
    for dataset in datasets:
        if dataset not in DATASET_RUN_DIRS:
            raise ValueError(f"Unsupported dataset {dataset!r}. Known: {sorted(DATASET_RUN_DIRS)}")
        for budget_key_value, locked_budget in sorted(locked.get("locked_by_budget", {}).items()):
            allowed_ids = set(call_plan.get(str(budget_key_value), {}).get(dataset, []))
            final_bundle = build_final_bundle(
                dataset,
                Path(args.runs_root) / STRICT_ENCODER_RUN_DIRS.get(dataset, DATASET_RUN_DIRS[dataset]),
                args.timecap_data_root,
                args.future_data_root,
                args.device,
                manifest,
                manifest_hash(manifest_path),
                final_banks,
                allowed_ids,
            )
            row, samples, missing_called = evaluate_budget(
                dataset,
                final_bundle,
                str(budget_key_value),
                locked_budget,
                args.write_all_samples,
            )
            table_rows.append(row)
            sample_rows.extend(samples)
            if missing_called:
                missing_called_by_budget.setdefault(str(budget_key_value), {})[dataset] = missing_called[:50]

    if missing_called_by_budget:
        return write_blocker(
            run_dir,
            args,
            "Final LLM prediction files do not cover all samples selected by the locked call gate.",
            {"missing_called_sample_ids": missing_called_by_budget},
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    write_csv(run_dir / "final_table.csv", table_rows, TABLE_FIELDS)
    write_text(run_dir / "final_table.md", markdown_table(table_rows, TABLE_FIELDS))
    write_csv(run_dir / "final_samples.csv", sample_rows, SAMPLE_FIELDS)
    write_jsonl(run_dir / "final_samples.jsonl", sample_rows)
    decision_hash = stable_hash({"table": table_rows, "samples": sample_rows})
    summary = {
        "method": "ttca_strict_locked_final",
        "status": "ok",
        "run_dir": str(run_dir),
        "strict_manifest": str(manifest_path),
        "strict_manifest_sha256": manifest_hash(manifest_path),
        "locked_hparams": str(locked_path),
        "decision_trace_hash": decision_hash,
        "uses_tuning_parameters": False,
        "uses_final_labels_for_adaptation": False,
        "uses_full_target_test_distribution": False,
        "final_labels_used_only_for_metrics": True,
        "rows": table_rows,
    }
    write_json(run_dir / "summary.json", json_safe(summary))
    print(json.dumps(json_safe(summary), ensure_ascii=True, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
