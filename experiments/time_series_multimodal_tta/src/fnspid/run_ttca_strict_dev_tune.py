from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

FNSPID_ROOT = Path(__file__).resolve().parent
SRC_ROOT = FNSPID_ROOT.parent
if str(FNSPID_ROOT) not in sys.path:
    sys.path.insert(0, str(FNSPID_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import ttt_structured_only as tta  # noqa: E402
from run_collaboration_router_lodo_gate import (  # noqa: E402
    DOMAIN_GROUPS,
    dataset_domain,
    probability_margin,
    safe_entropy,
    source_names_for_target,
    target_single_metrics,
)
from run_collaboration_router_oracle import as_numpy, metrics_for, value_delta  # noqa: E402
from run_conflict_reflection_pilot import (  # noqa: E402
    DATASET_RUN_DIRS,
    DEFAULT_RUNS_ROOT,
    REPO_ROOT,
    class_names_for_dataset,
    make_tta_args,
    resolve_device,
)
from run_ttca_sparse_call_gate import (  # noqa: E402
    call_scores,
    coarse_source_scores_no_target_llm,
    conflict_mask,
    source_call_score_distribution,
    source_threshold_for_budget,
)
from run_ttca_sparse_gate import build_source_calibration, evaluate_sparse_policy, lookup_calibration_scores  # noqa: E402
from strict_ttca_protocol import (  # noqa: E402
    DISALLOWED_MAIN_PROTOCOL_TERMS,
    STRICT_CALL_BUDGETS,
    STRICT_CALL_SCORERS,
    STRICT_ENCODER_RUN_DIRS,
    STRICT_MIN_BUCKET_N,
    STRICT_N_BINS,
    STRICT_SMOOTHING,
    STRICT_SOURCE_GROUP_MODE,
    STRICT_TASK_TYPE_THRESHOLDS,
    assert_manifest_strict_ok,
    budget_key,
    candidate_space,
    json_safe,
    load_manifest,
    load_prediction_banks,
    manifest_hash,
    manifest_rows,
    manifest_sample_ids,
    markdown_table,
    prediction_coverage,
    protocol_records_for_loader,
    split_csv,
    stable_hash,
    validate_prediction_file_splits,
    validate_prediction_files_against_manifest,
    write_csv,
    write_json,
    write_text,
)


DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_fnspid_structured"
    / "ttca_strict_dev_tune"
)

TABLE_FIELDS = [
    "candidate_id",
    "budget_key",
    "dataset",
    "source_datasets",
    "calib_n",
    "dev_n",
    "call_gate_mode",
    "call_scorer",
    "call_budget",
    "task_type_binary_threshold",
    "task_type_multi_threshold",
    "resolved_adoption_threshold",
    "source_call_threshold",
    "source_call_threshold_source_n",
    "source_call_threshold_source_called_n",
    "source_call_threshold_source_called_rate",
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
    "selected_correct_switches",
    "selected_harmful_switches",
    "selected_neutral_switches",
    "conflict_n",
    "conflict_ratio",
]

COVERAGE_FIELDS = ["dataset", "split", "n", "llm_covered_n", "llm_coverage"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Strict TTCA dev tuner. It uses a strict chrono manifest, calibrates on "
            "calib, selects on dev, and writes locked_hparams.json before final_test "
            "is touched."
        )
    )
    parser.add_argument(
        "--datasets",
        default="finance_sp500,finance_nikkei,weather_ny,weather_sf,weather_hs,healthcare_positive,healthcare_mortality",
    )
    parser.add_argument("--runs_root", default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default="ttca_strict_dev_tune")
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--strict_manifest", required=True)
    parser.add_argument(
        "--calib_llm_predictions",
        default="",
        help="Comma-separated calib-only LLM prediction files. Rows must not include y_true.",
    )
    parser.add_argument(
        "--dev_llm_predictions",
        default="",
        help="Comma-separated dev-only LLM prediction files. Rows must not include y_true.",
    )
    parser.add_argument("--min_llm_coverage", type=float, default=0.99)
    parser.add_argument("--selection_metric", choices=["f1_macro", "accuracy"], default="f1_macro")
    parser.add_argument("--allow_blocked_manifest_preflight", action="store_true", default=False)
    return parser.parse_args()


def write_blocker(run_dir: Path, args: argparse.Namespace, reason: str, extra: dict[str, Any] | None = None) -> int:
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": "ttca_strict_dev_tune",
        "status": "blocked",
        "reason": reason,
        "uses_test_split": False,
        "uses_test_labels": False,
        "uses_final_test": False,
        "uses_full_target_test_distribution": False,
        "loaded_default_released_test_llm_bank": False,
        "run_dir": str(run_dir),
        "args": vars(args),
    }
    if extra:
        summary.update(extra)
    write_json(run_dir / "summary.json", json_safe(summary))
    print(json.dumps(json_safe(summary), ensure_ascii=True, indent=2, sort_keys=True), flush=True)
    return 2


def load_records_by_id(dataset: str, data_root: str) -> dict[str, dict[str, Any]]:
    records, _meta = tta.load_timecap_records(dataset, data_root)
    return {str(row.get("sample_id", "")): row for row in records}


def build_protocol_bundle(
    dataset_name: str,
    run_dir: Path,
    timecap_data_root: str,
    device_arg: str,
    manifest: dict[str, Any],
    strict_manifest_sha256: str,
    calib_banks: dict[str, dict[str, int]],
    dev_banks: dict[str, dict[str, int]],
) -> dict[str, Any]:
    summary = tta.load_train_summary(run_dir)
    strict_info = summary.get("strict_protocol", {}) if isinstance(summary.get("strict_protocol"), dict) else {}
    if strict_info.get("enabled") is not True:
        raise RuntimeError(f"{dataset_name} encoder run is not a strict-manifest-trained run: {run_dir}")
    if strict_info.get("dataset") != dataset_name:
        raise RuntimeError(
            f"{dataset_name} encoder summary dataset mismatch: {strict_info.get('dataset')!r} in {run_dir}"
        )
    if strict_info.get("strict_manifest_sha256") != strict_manifest_sha256:
        raise RuntimeError(f"{dataset_name} encoder run was not trained from this strict manifest: {run_dir}")
    model_cfg = summary.get("model", {})
    dataset_meta = tta.timecap_dataset_metadata(dataset_name)
    class_names = class_names_for_dataset(dataset_name, summary)
    num_classes = len(class_names)
    price_features = tta.parse_price_features(
        ",".join(model_cfg.get("price_features", [])) if model_cfg.get("price_features") else "all",
        valid_features=dataset_meta["price_features"],
    )
    records_by_id = load_records_by_id(dataset_name, timecap_data_root)
    records = protocol_records_for_loader(
        records_by_id,
        manifest,
        dataset_name,
        {"train": "train", "calib": "val", "dev": "test"},
    )
    if not any(row["split"] == "train" for row in records):
        raise RuntimeError(f"{dataset_name} has no strict train records.")
    if not any(row["split"] == "val" for row in records):
        raise RuntimeError(f"{dataset_name} has no strict calib records.")
    if not any(row["split"] == "test" for row in records):
        raise RuntimeError(f"{dataset_name} has no strict dev records.")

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
    loader_args = make_tta_args(run_dir, timecap_data_root)
    loaders = {
        "train": tta.make_loader(datasets["train"], loader_args),
        "calib": tta.make_loader(datasets["val"], loader_args),
        "dev": tta.make_loader(datasets["test"], loader_args),
    }
    device = resolve_device(device_arg)
    model, _loaded_args, _checkpoint_path = tta.load_model(
        run_dir,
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
    calib_outputs = tta.collect_outputs(model, loaders["calib"], device, None)
    dev_outputs = tta.collect_outputs(model, loaders["dev"], device, None)
    calib_outputs, dev_outputs, static_base_stage, _context = tta.apply_static_evidence_context_base(
        model,
        {"train": loaders["train"], "val": loaders["calib"], "test": loaders["dev"]},
        dataset_name,
        calib_outputs,
        dev_outputs,
        loader_args,
        device,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "dataset": dataset_name,
        "class_names": tuple(class_names),
        "num_classes": num_classes,
        "calib": outputs_to_arrays(calib_outputs, calib_banks, num_classes),
        "dev": outputs_to_arrays(dev_outputs, dev_banks, num_classes),
        "static_base_stage": static_base_stage,
    }


def outputs_to_arrays(
    outputs: dict[str, Any],
    llm_banks: dict[str, dict[str, int]],
    num_classes: int,
) -> dict[str, Any]:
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


def data_for_split(bundle: dict[str, Any], split: str) -> dict[str, Any]:
    return {
        "dataset": bundle["dataset"],
        "split": split,
        "class_names": bundle["class_names"],
        "num_classes": bundle["num_classes"],
        "arrays": bundle[split],
    }


def evaluate_candidate(
    candidate_id: str,
    target_name: str,
    target_data: dict[str, Any],
    source_data: dict[str, dict[str, Any]],
    call_scorer: str,
    call_budget: float,
    threshold_pair: tuple[float, float],
) -> dict[str, Any]:
    default_expert = "encoder"
    arrays = target_data["arrays"]
    calibration = build_source_calibration(
        target_name,
        source_data,
        default_expert,
        STRICT_N_BINS,
        STRICT_MIN_BUCKET_N,
        STRICT_SMOOTHING,
    )
    source_gain, source_precision, _used_levels, _used_keys = lookup_calibration_scores(
        arrays,
        default_expert,
        calibration,
    )
    coarse_gain, coarse_precision, _coarse_keys = coarse_source_scores_no_target_llm(arrays, calibration)
    scores, eligible = call_scores(arrays, call_scorer, coarse_gain, coarse_precision)
    source_scores, source_eligible = source_call_score_distribution(source_data, call_scorer, calibration)
    threshold, source_n, source_called_n, source_called_rate = source_threshold_for_budget(
        source_scores,
        source_eligible,
        call_budget,
    )
    if float(call_budget) >= 1.0:
        called = np.ones(scores.shape[0], dtype=bool)
    else:
        called = np.zeros(scores.shape[0], dtype=bool) if threshold is None else eligible & (scores >= float(threshold))
    conflict = conflict_mask(arrays)
    binary_threshold, multi_threshold = threshold_pair
    resolved_threshold = binary_threshold if target_data["num_classes"] == 2 else multi_threshold
    selected = called & conflict & (source_precision >= float(resolved_threshold)) & (source_gain > 0.0)
    evaluation = evaluate_sparse_policy(target_data, default_expert, selected)
    single = target_single_metrics(target_data)
    encoder_f1 = single["encoder"]["f1_macro"]
    llm_f1 = single["llm"]["f1_macro"]
    selected_f1 = evaluation["metrics"]["f1_macro"]
    return {
        "candidate_id": candidate_id,
        "budget_key": budget_key(call_budget),
        "dataset": target_name,
        "source_datasets": ",".join(source_data.keys()),
        "calib_n": int(sum(int(data["arrays"]["y_true"].shape[0]) for data in source_data.values())),
        "dev_n": int(arrays["y_true"].shape[0]),
        "call_gate_mode": "source_threshold",
        "call_scorer": call_scorer,
        "call_budget": float(call_budget),
        "task_type_binary_threshold": float(binary_threshold),
        "task_type_multi_threshold": float(multi_threshold),
        "resolved_adoption_threshold": float(resolved_threshold),
        "source_call_threshold": threshold,
        "source_call_threshold_source_n": source_n,
        "source_call_threshold_source_called_n": source_called_n,
        "source_call_threshold_source_called_rate": source_called_rate,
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
        "selected_correct_switches": evaluation["correct_switches"],
        "selected_harmful_switches": evaluation["harmful_switches"],
        "selected_neutral_switches": evaluation["neutral_switches"],
        "conflict_n": int(conflict.sum()),
        "conflict_ratio": float(conflict.mean()) if conflict.size else 0.0,
    }


def locked_dataset_calibration(
    target_name: str,
    source_data: dict[str, dict[str, Any]],
    call_scorer: str,
    call_budget: float,
) -> dict[str, Any]:
    default_expert = "encoder"
    calibration = build_source_calibration(
        target_name,
        source_data,
        default_expert,
        STRICT_N_BINS,
        STRICT_MIN_BUCKET_N,
        STRICT_SMOOTHING,
    )
    source_scores, source_eligible = source_call_score_distribution(source_data, call_scorer, calibration)
    threshold, source_n, source_called_n, source_called_rate = source_threshold_for_budget(
        source_scores,
        source_eligible,
        call_budget,
    )
    return {
        "target_dataset": target_name,
        "source_datasets": [str(name) for name in source_data.keys()],
        "default_expert": default_expert,
        "calibration": calibration,
        "source_call_threshold": threshold,
        "source_call_threshold_source_n": source_n,
        "source_call_threshold_source_called_n": source_called_n,
        "source_call_threshold_source_called_rate": source_called_rate,
    }


def summarize_candidates(rows: list[dict[str, Any]], selection_metric: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    metric_field = "selected_f1" if selection_metric == "f1_macro" else "selected_acc"
    for row in rows:
        grouped.setdefault(str(row["candidate_id"]), []).append(row)
    summary: dict[str, dict[str, Any]] = {}
    for candidate_id, candidate_rows in grouped.items():
        first = candidate_rows[0]
        weighted_metric = float(np.mean([row[metric_field] for row in candidate_rows]))
        summary[candidate_id] = {
            "candidate_id": candidate_id,
            "budget_key": first["budget_key"],
            "call_gate_mode": first["call_gate_mode"],
            "call_scorer": first["call_scorer"],
            "call_budget": first["call_budget"],
            "task_type_binary_threshold": first["task_type_binary_threshold"],
            "task_type_multi_threshold": first["task_type_multi_threshold"],
            "n_datasets": len(candidate_rows),
            "unweighted_selected_f1": float(np.mean([row["selected_f1"] for row in candidate_rows])),
            "weighted_selected_f1": float(np.mean([row["selected_f1"] for row in candidate_rows])),
            "unweighted_selected_acc": float(np.mean([row["selected_acc"] for row in candidate_rows])),
            "weighted_selection_metric": weighted_metric,
            "mean_called_rate": float(np.mean([row["called_rate"] for row in candidate_rows])),
            "mean_switch_rate": float(np.mean([row["selected_switch_rate"] for row in candidate_rows])),
            "weighted_harmful_switch_rate": float(
                np.mean([row["selected_harmful_switches"] / max(1, row["dev_n"]) for row in candidate_rows])
            ),
            "total_correct_switches": int(sum(int(row["selected_correct_switches"]) for row in candidate_rows)),
            "total_harmful_switches": int(sum(int(row["selected_harmful_switches"]) for row in candidate_rows)),
        }
    return summary


def candidate_sort_key(item: tuple[str, dict[str, Any]]) -> tuple[float, int, float, float, str]:
    candidate_id, row = item
    metric = row.get("weighted_selection_metric")
    metric_value = float(metric) if metric is not None else -1e9
    return (
        -metric_value,
        int(round(float(row.get("weighted_harmful_switch_rate", 0.0)) * 1_000_000)),
        float(row.get("mean_called_rate", 0.0)),
        float(row.get("mean_switch_rate", 0.0)),
        candidate_id,
    )


def coverage_rows_for_split(
    manifest: dict[str, Any],
    datasets: list[str],
    split: str,
    banks: dict[str, dict[str, int]],
) -> list[dict[str, Any]]:
    rows = []
    for dataset in datasets:
        ids = [str(row["sample_id"]) for row in manifest_rows(manifest, dataset, split)]
        covered_n, coverage = prediction_coverage(ids, banks)
        rows.append(
            {
                "dataset": dataset,
                "split": split,
                "n": len(ids),
                "llm_covered_n": covered_n,
                "llm_coverage": coverage,
            }
        )
    return rows


def main() -> int:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.run_name
    manifest_path = Path(args.strict_manifest)
    manifest = load_manifest(manifest_path)
    if manifest.get("status") != "ok":
        if args.allow_blocked_manifest_preflight:
            return write_blocker(
                run_dir,
                args,
                "Strict manifest is blocked; split audit is not clean.",
                {"strict_manifest_status": manifest.get("status"), "strict_manifest": str(manifest_path)},
            )
        assert_manifest_strict_ok(manifest)
    else:
        assert_manifest_strict_ok(manifest)

    datasets = split_csv(args.datasets)
    if set(datasets) != set(manifest.get("datasets", [])):
        raise ValueError("Tuning datasets must match strict manifest datasets exactly.")
    if manifest.get("candidate_space_hash") != stable_hash(candidate_space()):
        raise ValueError("Strict manifest candidate_space_hash does not match the registered strict grid.")

    calib_paths = [Path(path) for path in split_csv(args.calib_llm_predictions)]
    dev_paths = [Path(path) for path in split_csv(args.dev_llm_predictions)]
    if not calib_paths or not dev_paths:
        return write_blocker(
            run_dir,
            args,
            "Strict tuning requires both --calib_llm_predictions and --dev_llm_predictions.",
        )
    validate_prediction_file_splits(calib_paths, {"calib"})
    validate_prediction_file_splits(dev_paths, {"dev"})
    validate_prediction_files_against_manifest(calib_paths, manifest, {"calib"})
    validate_prediction_files_against_manifest(dev_paths, manifest, {"dev"})
    calib_banks = load_prediction_banks(calib_paths)
    dev_banks = load_prediction_banks(dev_paths)

    coverage_rows = coverage_rows_for_split(manifest, datasets, "calib", calib_banks)
    coverage_rows.extend(coverage_rows_for_split(manifest, datasets, "dev", dev_banks))
    low_coverage = [row for row in coverage_rows if float(row["llm_coverage"]) < float(args.min_llm_coverage)]
    if low_coverage:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_csv(run_dir / "llm_coverage.csv", coverage_rows, COVERAGE_FIELDS)
        write_text(run_dir / "llm_coverage.md", markdown_table(coverage_rows, COVERAGE_FIELDS))
        return write_blocker(
            run_dir,
            args,
            "Calib/dev LLM prediction coverage is below the strict threshold.",
            {"coverage": coverage_rows, "low_coverage": low_coverage},
        )

    prepared: dict[str, dict[str, Any]] = {}
    encoder_run_dirs: dict[str, str] = {}
    for dataset in datasets:
        if dataset not in DATASET_RUN_DIRS:
            raise ValueError(f"Unsupported dataset {dataset!r}. Known: {sorted(DATASET_RUN_DIRS)}")
        dataset_run_dir = Path(args.runs_root) / STRICT_ENCODER_RUN_DIRS.get(dataset, DATASET_RUN_DIRS[dataset])
        encoder_run_dirs[dataset] = str(dataset_run_dir)
        prepared[dataset] = build_protocol_bundle(
            dataset,
            dataset_run_dir,
            args.timecap_data_root,
            args.device,
            manifest,
            manifest_hash(manifest_path),
            calib_banks,
            dev_banks,
        )

    table_rows: list[dict[str, Any]] = []
    for scorer in STRICT_CALL_SCORERS:
        for budget in STRICT_CALL_BUDGETS:
            for binary_threshold, multi_threshold in STRICT_TASK_TYPE_THRESHOLDS:
                candidate_id = (
                    f"gate=source_threshold|scorer={scorer}|budget={float(budget):.4f}|"
                    f"thresholds={float(binary_threshold):.4f}:{float(multi_threshold):.4f}"
                )
                for target in datasets:
                    source_names = source_names_for_target(target, datasets, STRICT_SOURCE_GROUP_MODE)
                    source_data = {
                        name: data_for_split(prepared[name], "calib")
                        for name in source_names
                    }
                    table_rows.append(
                        evaluate_candidate(
                            candidate_id,
                            target,
                            data_for_split(prepared[target], "dev"),
                            source_data,
                            scorer,
                            budget,
                            (binary_threshold, multi_threshold),
                        )
                    )

    candidate_summary = summarize_candidates(table_rows, args.selection_metric)
    locked_by_budget: dict[str, dict[str, Any]] = {}
    for budget in STRICT_CALL_BUDGETS:
        key = budget_key(budget)
        budget_candidates = {
            candidate_id: row for candidate_id, row in candidate_summary.items() if row["budget_key"] == key
        }
        if not budget_candidates:
            raise RuntimeError(f"No candidates evaluated for budget {key}.")
        best_id, best = sorted(budget_candidates.items(), key=candidate_sort_key)[0]
        per_dataset_calibration = {}
        for target in datasets:
            source_names = source_names_for_target(target, datasets, STRICT_SOURCE_GROUP_MODE)
            source_data = {name: data_for_split(prepared[name], "calib") for name in source_names}
            per_dataset_calibration[target] = locked_dataset_calibration(
                target,
                source_data,
                str(best["call_scorer"]),
                float(best["call_budget"]),
            )
        locked_by_budget[key] = {
            "candidate_id": best_id,
            "call_gate_mode": "source_threshold",
            "call_scorer": best["call_scorer"],
            "call_budget": float(best["call_budget"]),
            "task_type_binary_threshold": float(best["task_type_binary_threshold"]),
            "task_type_multi_threshold": float(best["task_type_multi_threshold"]),
            "selection": best,
            "per_dataset_calibration": per_dataset_calibration,
        }

    locked_hparams = {
        "protocol": "ttca_strict_locked_hparams_v1",
        "source": "calib_dev_strict_chrono",
        "strict_manifest": str(manifest_path),
        "strict_manifest_sha256": manifest_hash(manifest_path),
        "candidate_space": candidate_space(),
        "candidate_space_hash": stable_hash(candidate_space()),
        "selection_metric": args.selection_metric,
        "selection_split": "dev",
        "calibration_split": "calib",
        "source_group_mode": STRICT_SOURCE_GROUP_MODE,
        "default_expert": "encoder",
        "n_bins": STRICT_N_BINS,
        "min_bucket_n": STRICT_MIN_BUCKET_N,
        "smoothing": STRICT_SMOOTHING,
        "encoder_run_dirs": encoder_run_dirs,
        "locked_by_budget": locked_by_budget,
        "no_peeking_flags": {
            "uses_final_test_for_selection": False,
            "uses_test_labels_for_selection": False,
            "uses_full_target_distribution": False,
            "uses_target_topk": False,
            "uses_js_cap": False,
            "uses_stream_js_guard": False,
            "loaded_released_test_only_llm_bank": False,
        },
        "disallowed_for_strict_main": list(DISALLOWED_MAIN_PROTOCOL_TERMS),
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    write_csv(run_dir / "dev_tuning_table.csv", table_rows, TABLE_FIELDS)
    write_text(run_dir / "dev_tuning_table.md", markdown_table(table_rows, TABLE_FIELDS))
    write_json(run_dir / "candidate_summary.json", json_safe(candidate_summary))
    write_json(run_dir / "locked_hparams.json", json_safe(locked_hparams))
    write_csv(run_dir / "llm_coverage.csv", coverage_rows, COVERAGE_FIELDS)
    write_text(run_dir / "llm_coverage.md", markdown_table(coverage_rows, COVERAGE_FIELDS))
    report = [
        "# Strict TTCA Dev Tuning Report",
        "",
        "Status: ok",
        "",
        "- Old train/val/test results are diagnostic only.",
        "- Calib builds source reliability and source call thresholds.",
        "- Dev selects the locked candidate separately for each preregistered budget.",
        "- Final test is not read by this script.",
        "- JS cap, stream JS guard, target top-k, target quantiles, and source test labels are not in the grid.",
        "",
        f"Candidate space hash: `{locked_hparams['candidate_space_hash']}`",
        f"Manifest SHA256: `{locked_hparams['strict_manifest_sha256']}`",
    ]
    write_text(run_dir / "dev_tuning_report.md", "\n".join(report) + "\n")
    summary = {
        "method": "ttca_strict_dev_tune",
        "status": "ok",
        "uses_final_test": False,
        "uses_test_labels": False,
        "uses_full_target_test_distribution": False,
        "loaded_default_released_test_llm_bank": False,
        "uses_dev_labels_for_hyperparameter_selection": True,
        "run_dir": str(run_dir),
        "datasets": datasets,
        "domain_groups": DOMAIN_GROUPS,
        "coverage": coverage_rows,
        "locked_hparams": locked_hparams,
        "encoder_run_dirs": encoder_run_dirs,
        "args": vars(args),
    }
    write_json(run_dir / "summary.json", json_safe(summary))
    print(json.dumps(json_safe(summary), ensure_ascii=True, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
