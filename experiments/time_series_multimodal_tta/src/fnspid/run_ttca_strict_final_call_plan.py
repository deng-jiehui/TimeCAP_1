from __future__ import annotations

import argparse
import json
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
from run_collaboration_router_lodo_gate import probability_margin, safe_entropy  # noqa: E402
from run_collaboration_router_oracle import as_numpy  # noqa: E402
from run_conflict_reflection_pilot import (  # noqa: E402
    DATASET_RUN_DIRS,
    DEFAULT_RUNS_ROOT,
    REPO_ROOT,
    class_names_for_dataset,
    make_tta_args,
    resolve_device,
)
from run_ttca_sparse_call_gate import call_scores, coarse_source_scores_no_target_llm  # noqa: E402
from strict_ttca_protocol import (  # noqa: E402
    STRICT_ENCODER_RUN_DIRS,
    assert_manifest_strict_ok,
    json_safe,
    load_future_records,
    load_manifest,
    manifest_hash,
    manifest_rows,
    protocol_records_for_loader,
    split_csv,
    stable_hash,
    write_json,
    write_jsonl,
)


DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_fnspid_structured"
    / "ttca_strict_final_call_plan"
)
DEFAULT_FUTURE_DATA_ROOT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "strict_ttca_future_import"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate locked strict TTCA final_test LLM call plans from locked_hparams. "
            "This stage uses no final labels and writes only sample ids to call."
        )
    )
    parser.add_argument(
        "--datasets",
        default="finance_sp500,finance_nikkei,weather_ny,weather_sf,weather_hs,healthcare_positive,healthcare_mortality",
    )
    parser.add_argument("--runs_root", default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--future_data_root", default=str(DEFAULT_FUTURE_DATA_ROOT))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--strict_manifest", required=True)
    parser.add_argument("--locked_hparams", required=True)
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default="ttca_strict_final_call_plan")
    return parser.parse_args()


def base_records_by_id(dataset: str, data_root: str) -> dict[str, dict[str, Any]]:
    records, _meta = tta.load_timecap_records(dataset, data_root)
    return {str(row.get("sample_id", "")): row for row in records}


def all_records_by_id(dataset: str, timecap_data_root: str, future_data_root: str) -> dict[str, dict[str, Any]]:
    records = base_records_by_id(dataset, timecap_data_root)
    for row in load_future_records(Path(future_data_root), dataset):
        records[str(row.get("sample_id", ""))] = row
    return records


def build_final_arrays_without_labels(
    dataset_name: str,
    dataset_run_dir: Path,
    timecap_data_root: str,
    future_data_root: str,
    device_arg: str,
    manifest: dict[str, Any],
    strict_manifest_sha256: str,
) -> dict[str, Any]:
    summary = tta.load_train_summary(dataset_run_dir)
    strict_info = summary.get("strict_protocol", {}) if isinstance(summary.get("strict_protocol"), dict) else {}
    if strict_info.get("enabled") is not True:
        raise RuntimeError(f"{dataset_name} encoder run is not a strict-manifest-trained run: {dataset_run_dir}")
    if strict_info.get("dataset") != dataset_name:
        raise RuntimeError(f"{dataset_name} encoder summary dataset mismatch: {strict_info.get('dataset')!r}")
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
    static_stage, static_context = tta.prepare_static_evidence_context_base_context(
        model,
        loaders,
        dataset_name,
        loader_args,
        device,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    final_outputs = tta.apply_static_evidence_context_outputs(final_outputs, static_context)
    base_probs = torch.softmax(final_outputs["logits"], dim=-1)
    probs_np = as_numpy(base_probs).astype(float)
    # Shape-compatible dummy labels; call scoring never reads ground truth.
    dummy_y = np.zeros(probs_np.shape[0], dtype=int)
    return {
        "dataset": dataset_name,
        "class_names": tuple(class_names),
        "num_classes": num_classes,
        "static_base_stage": static_stage,
        "arrays": {
            "sample_ids": [str(item) for item in final_outputs["sample_ids"]],
            "y_true": dummy_y,
            "encoder_probs": probs_np,
            "encoder_pred": as_numpy(base_probs.argmax(dim=-1)).astype(int),
            "encoder_confidence": as_numpy(base_probs.max(dim=-1).values).astype(float),
            "encoder_entropy": safe_entropy(probs_np),
            "encoder_margin": probability_margin(probs_np),
            "llm_probs": np.zeros_like(probs_np),
            "llm_pred": np.zeros(probs_np.shape[0], dtype=int),
            "llm_confidence": np.zeros(probs_np.shape[0], dtype=float),
            "llm_entropy": np.zeros(probs_np.shape[0], dtype=float),
            "llm_margin": np.zeros(probs_np.shape[0], dtype=float),
            "llm_covered": np.zeros(probs_np.shape[0], dtype=bool),
        },
    }


def called_for_budget(arrays: dict[str, Any], locked_budget: dict[str, Any], dataset: str) -> tuple[np.ndarray, np.ndarray]:
    calibration_packet = locked_budget.get("per_dataset_calibration", {}).get(dataset)
    if not calibration_packet:
        raise RuntimeError(f"locked_hparams lacks per-dataset calibration for {dataset}.")
    calibration = calibration_packet["calibration"]
    coarse_gain, coarse_precision, _coarse_keys = coarse_source_scores_no_target_llm(arrays, calibration)
    scores, eligible = call_scores(arrays, str(locked_budget["call_scorer"]), coarse_gain, coarse_precision)
    if float(locked_budget["call_budget"]) >= 1.0:
        called = np.ones(scores.shape[0], dtype=bool)
    else:
        threshold = calibration_packet.get("source_call_threshold")
        called = np.zeros(scores.shape[0], dtype=bool) if threshold is None else eligible & (scores >= float(threshold))
    return called, scores


def main() -> int:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.run_name
    manifest_path = Path(args.strict_manifest)
    locked_path = Path(args.locked_hparams)
    manifest = load_manifest(manifest_path)
    assert_manifest_strict_ok(manifest)
    if not locked_path.exists():
        raise FileNotFoundError(f"Missing locked_hparams.json: {locked_path}")
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    if locked.get("protocol") != "ttca_strict_locked_hparams_v1":
        raise ValueError("Unexpected locked_hparams protocol.")
    if locked.get("strict_manifest_sha256") != manifest_hash(manifest_path):
        raise ValueError("locked_hparams was not generated from this strict manifest.")

    datasets = split_csv(args.datasets)
    if set(datasets) != set(manifest.get("datasets", [])):
        raise ValueError("Call-plan datasets must match strict manifest datasets exactly.")

    union_ids: set[str] = set()
    budget_rows: list[dict[str, Any]] = []
    per_budget_ids: dict[str, list[str]] = {}
    per_budget_dataset_ids: dict[str, dict[str, list[str]]] = {}
    for dataset in datasets:
        final_bundle = build_final_arrays_without_labels(
            dataset,
            Path(args.runs_root) / STRICT_ENCODER_RUN_DIRS.get(dataset, DATASET_RUN_DIRS[dataset]),
            args.timecap_data_root,
            args.future_data_root,
            args.device,
            manifest,
            manifest_hash(manifest_path),
        )
        arrays = final_bundle["arrays"]
        for budget_key, locked_budget in sorted(locked.get("locked_by_budget", {}).items()):
            called, scores = called_for_budget(arrays, locked_budget, dataset)
            called_ids = [arrays["sample_ids"][idx] for idx in np.flatnonzero(called)]
            union_ids.update(called_ids)
            per_budget_ids.setdefault(str(budget_key), []).extend(called_ids)
            per_budget_dataset_ids.setdefault(str(budget_key), {})[dataset] = called_ids
            budget_rows.append(
                {
                    "dataset": dataset,
                    "budget_key": str(budget_key),
                    "candidate_id": locked_budget.get("candidate_id"),
                    "n": len(arrays["sample_ids"]),
                    "called_n": len(called_ids),
                    "called_rate": float(len(called_ids) / max(1, len(arrays["sample_ids"]))),
                    "call_budget": float(locked_budget["call_budget"]),
                    "call_scorer": locked_budget["call_scorer"],
                    "called_sample_ids_sha256": stable_hash(called_ids),
                    "max_call_score": float(np.max(scores)) if scores.size else None,
                    "min_call_score_called": float(np.min(scores[called])) if int(called.sum()) else None,
                }
            )

    union_list = sorted(union_ids)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "called_sample_ids_union.json", {"sample_ids": union_list})
    for budget_key, ids in sorted(per_budget_ids.items()):
        unique_ids = sorted(set(ids))
        write_json(run_dir / f"called_sample_ids_budget_{budget_key}.json", {"sample_ids": unique_ids})
    write_json(run_dir / "called_sample_ids_by_budget_dataset.json", per_budget_dataset_ids)
    write_jsonl(run_dir / "call_plan_rows.jsonl", budget_rows)
    summary = {
        "method": "ttca_strict_final_call_plan",
        "status": "ok",
        "run_dir": str(run_dir),
        "strict_manifest": str(manifest_path),
        "strict_manifest_sha256": manifest_hash(manifest_path),
        "locked_hparams": str(locked_path),
        "union_called_n": len(union_list),
        "union_called_sample_ids_sha256": stable_hash(union_list),
        "rows": budget_rows,
        "no_peeking_flags": {
            "uses_final_labels": False,
            "uses_final_labels_for_adaptation": False,
            "uses_full_target_distribution": False,
            "writes_only_call_ids": True,
        },
    }
    write_json(run_dir / "summary.json", json_safe(summary))
    print(json.dumps(json_safe(summary), ensure_ascii=True, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
