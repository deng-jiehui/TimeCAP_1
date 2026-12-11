from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

FNSPID_ROOT = Path(__file__).resolve().parent
SRC_ROOT = FNSPID_ROOT.parent
if str(FNSPID_ROOT) not in sys.path:
    sys.path.insert(0, str(FNSPID_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from strict_ttca_protocol import DEFAULT_STRICT_DATASETS, load_manifest, manifest_hash, split_csv, write_json  # noqa: E402
from train_structured_only import load_timecap_records, timecap_dataset_metadata  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CLEAN_ROOT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_timecap_ttca"
    / "ttca_clean_two_expert_v1"
)
DEFAULT_MANIFEST = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_timecap_ttca"
    / "ttca_original_split_protocol"
    / "original_train_val_test_single_val_v1"
    / "split_manifest.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a strict TTCA general adapter encoder bank.")
    parser.add_argument("--datasets", default=",".join(DEFAULT_STRICT_DATASETS))
    parser.add_argument("--seeds", default="2022,2024,2026")
    parser.add_argument("--strict_manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--clean_root", default=str(DEFAULT_CLEAN_ROOT))
    parser.add_argument("--base_bank_pattern", default="encoder_bank/expdoc_patch_seed{seed}")
    parser.add_argument("--output_bank_pattern", default="encoder_bank/ttca_general_adapter_v1_seed{seed}")
    parser.add_argument("--summary_root", default=None)
    parser.add_argument("--c_grid", default="0.003,0.01,0.03,0.1,0.3,1,3,10")
    parser.add_argument("--alpha_grid", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.75,1")
    parser.add_argument("--min_delta_vs_base", type=float, default=0.0)
    parser.add_argument("--seed_offset", type=int, default=0)
    return parser.parse_args()


def csv_floats(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def rows_for_split(manifest: dict[str, Any], dataset: str, split: str) -> list[dict[str, Any]]:
    return sorted(
        [
            row
            for row in manifest.get("samples", [])
            if row.get("dataset") == dataset and row.get("protocol_split") == split
        ],
        key=lambda row: (float(row.get("order_value", 0.0)), str(row.get("sample_id", ""))),
    )


def split_records(manifest: dict[str, Any], records_by_id: dict[str, dict[str, Any]], dataset: str) -> dict[str, list[dict]]:
    out = {}
    for split in ("train", "val", "final_test"):
        rows = rows_for_split(manifest, dataset, split)
        out[split] = [records_by_id[str(row["sample_id"])] for row in rows]
    return out


def record_window(record: dict, feature_names: tuple[str, ...]) -> np.ndarray:
    return np.asarray(
        [[float(row.get(name, 0.0) or 0.0) for name in feature_names] for row in record.get("x_price", [])],
        dtype=np.float64,
    )


def windows_for(records: list[dict], feature_names: tuple[str, ...]) -> np.ndarray:
    return np.stack([record_window(row, feature_names) for row in records], axis=0)


def labels_for(records: list[dict]) -> np.ndarray:
    return np.asarray([int(row["label_id"]) for row in records], dtype=int)


def channel_slope(x: np.ndarray) -> np.ndarray:
    t = np.arange(x.shape[1], dtype=np.float64)
    t = (t - t.mean()) / (t.std() + 1e-8)
    centered = x - x.mean(axis=1, keepdims=True)
    return (centered * t.reshape(1, -1, 1)).mean(axis=1)


def autocorr1(x: np.ndarray) -> np.ndarray:
    if x.shape[1] < 3:
        return np.zeros((x.shape[0], x.shape[2]), dtype=np.float64)
    a = x[:, :-1, :] - x[:, :-1, :].mean(axis=1, keepdims=True)
    b = x[:, 1:, :] - x[:, 1:, :].mean(axis=1, keepdims=True)
    denom = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1)) + 1e-8
    return (a * b).sum(axis=1) / denom


def corr_features(x: np.ndarray) -> np.ndarray:
    n, _seq, channels = x.shape
    if channels <= 1:
        return np.zeros((n, 0), dtype=np.float64)
    out = []
    for item in x:
        corr = np.corrcoef(item.T)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        out.append(corr[np.triu_indices(channels, k=1)])
    return np.asarray(out, dtype=np.float64)


def fft_features(x: np.ndarray) -> np.ndarray:
    eps = 1e-8
    centered = x - x.mean(axis=1, keepdims=True)
    magnitude = np.abs(np.fft.rfft(centered, axis=1))
    power = magnitude * magnitude
    non_dc = power[:, 1:, :]
    if non_dc.shape[1] == 0:
        return np.zeros((x.shape[0], 0), dtype=np.float64)
    total = non_dc.sum(axis=1) + eps
    bins = non_dc.shape[1]
    low_end = max(1, min(2, bins))
    mid_end = max(low_end + 1, min(5, bins))
    low = non_dc[:, :low_end, :].sum(axis=1) / total
    mid = non_dc[:, low_end:mid_end, :].sum(axis=1) / total if mid_end > low_end else np.zeros_like(total)
    high = non_dc[:, mid_end:, :].sum(axis=1) / total if mid_end < bins else np.zeros_like(total)
    freqs = np.arange(1, bins + 1, dtype=np.float64).reshape(1, -1, 1)
    centroid = (non_dc * freqs).sum(axis=1) / total / max(1, bins)
    share = non_dc / total[:, None, :]
    entropy = -(share * np.log(share + eps)).sum(axis=1) / np.log(max(2, bins))
    dominant = non_dc.max(axis=1) / total
    return np.concatenate([np.log1p(magnitude).reshape(x.shape[0], -1), low, mid, high, centroid, entropy, dominant], axis=1)


def engineer_features(windows: np.ndarray) -> np.ndarray:
    eps = 1e-8
    x = np.asarray(windows, dtype=np.float64)
    diff = np.diff(x, axis=1)
    first = x[:, 0, :]
    last = x[:, -1, :]
    rel = (x - first[:, None, :]) / (np.abs(first[:, None, :]) + eps)
    recent = x[:, -max(2, x.shape[1] // 4) :, :].mean(axis=1)
    early = x[:, : max(2, x.shape[1] // 4), :].mean(axis=1)
    blocks = [
        first,
        last,
        x.mean(axis=1),
        x.std(axis=1),
        x.min(axis=1),
        x.max(axis=1),
        np.quantile(x, 0.25, axis=1),
        np.quantile(x, 0.75, axis=1),
        last - first,
        recent - early,
        channel_slope(x),
        diff.mean(axis=1),
        diff.std(axis=1),
        diff[:, -1, :],
        rel[:, -1, :],
        rel.mean(axis=1),
        rel.std(axis=1),
        autocorr1(x),
        corr_features(x),
        fft_features(x),
    ]
    return np.nan_to_num(np.concatenate(blocks, axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def expand_proba(model: LogisticRegression, proba: np.ndarray, num_classes: int) -> np.ndarray:
    out = np.zeros((proba.shape[0], num_classes), dtype=np.float64)
    for idx, class_id in enumerate(model.classes_):
        out[:, int(class_id)] = proba[:, idx]
    row_sum = out.sum(axis=1, keepdims=True)
    return out / np.clip(row_sum, 1e-12, None)


def metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    pred = np.argmax(probs, axis=1)
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1_macro": float(f1_score(y_true, pred, average="macro")),
    }
    try:
        if probs.shape[1] == 2:
            out["auroc"] = float(roc_auc_score(y_true, probs[:, 1]))
        else:
            out["auroc"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        out["auroc"] = float("nan")
    return out


def fit_adapter(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_final: np.ndarray,
    c_grid: list[float],
    num_classes: int,
    seed: int,
) -> dict[str, Any]:
    best = None
    rows = []
    for c_value in c_grid:
        scaler = StandardScaler().fit(x_train)
        model = LogisticRegression(
            C=float(c_value),
            class_weight="balanced",
            max_iter=2000,
            random_state=int(seed),
        )
        model.fit(scaler.transform(x_train), y_train)
        val_prob = expand_proba(model, model.predict_proba(scaler.transform(x_val)), num_classes)
        row = {"C": float(c_value), **metrics(y_val, val_prob)}
        rows.append(row)
        key = (row["f1_macro"], row["accuracy"], row.get("auroc", -1.0))
        if best is None or key > best["key"]:
            best = {
                "key": key,
                "C": float(c_value),
                "model": model,
                "scaler": scaler,
                "val_prob": val_prob,
                "row": row,
            }
    if best is None:
        raise RuntimeError("No adapter candidate was fitted.")
    final_prob = expand_proba(best["model"], best["model"].predict_proba(best["scaler"].transform(x_final)), num_classes)
    return {**best, "final_prob": final_prob, "grid": rows}


def load_base_split(base_root: Path, dataset: str, split: str) -> dict[str, np.ndarray]:
    data = np.load(base_root / dataset / f"{split}.npz", allow_pickle=False)
    return {key: data[key] for key in data.files}


def select_fusion(
    base_val: np.ndarray,
    adapter_val: np.ndarray,
    y_val: np.ndarray,
    alpha_grid: list[float],
    min_delta_vs_base: float,
) -> dict[str, Any]:
    base_row = metrics(y_val, base_val)
    best = {"alpha": 0.0, "val_prob": base_val, "row": {"alpha": 0.0, **base_row}, "key": (base_row["f1_macro"], base_row["accuracy"], base_row.get("auroc", -1.0))}
    rows = [best["row"]]
    for alpha in alpha_grid:
        alpha = float(alpha)
        if alpha == 0.0:
            continue
        prob = (1.0 - alpha) * base_val + alpha * adapter_val
        prob = prob / np.clip(prob.sum(axis=1, keepdims=True), 1e-12, None)
        row = {"alpha": alpha, **metrics(y_val, prob)}
        rows.append(row)
        key = (row["f1_macro"], row["accuracy"], row.get("auroc", -1.0))
        if key > best["key"]:
            best = {"alpha": alpha, "val_prob": prob, "row": row, "key": key}
    if best["row"]["f1_macro"] < base_row["f1_macro"] + float(min_delta_vs_base):
        best = {
            "alpha": 0.0,
            "val_prob": base_val,
            "row": {"alpha": 0.0, **base_row, "fallback_reason": "below_base_plus_min_delta"},
            "key": (base_row["f1_macro"], base_row["accuracy"], base_row.get("auroc", -1.0)),
        }
    return {"selected": best, "grid": rows, "base": base_row}


def copy_strict_protocol(base_meta: dict[str, Any], manifest_path: Path, manifest: dict[str, Any], dataset: str) -> dict[str, Any]:
    strict = dict(base_meta.get("strict_protocol", {}))
    strict.update(
        {
            "enabled": True,
            "dataset": dataset,
            "strict_manifest": str(manifest_path.resolve()),
            "strict_manifest_sha256": manifest_hash(manifest_path),
            "protocol": manifest.get("protocol"),
            "final_test_excluded_from_encoder_training": True,
            "final_test_excluded_from_checkpoint_selection": True,
        }
    )
    return strict


def process_dataset(args: argparse.Namespace, manifest: dict[str, Any], dataset: str, seed: int) -> dict[str, Any]:
    clean_root = Path(args.clean_root)
    base_root = clean_root / args.base_bank_pattern.format(seed=seed)
    out_root = clean_root / args.output_bank_pattern.format(seed=seed)
    out_dir = out_root / dataset
    records, _meta = load_timecap_records(dataset, args.timecap_data_root)
    records_by_id = {str(row["sample_id"]): row for row in records}
    splits = split_records(manifest, records_by_id, dataset)
    feature_names = tuple(timecap_dataset_metadata(dataset)["price_features"])
    x_train = engineer_features(windows_for(splits["train"], feature_names))
    x_val = engineer_features(windows_for(splits["val"], feature_names))
    x_final = engineer_features(windows_for(splits["final_test"], feature_names))
    y_train = labels_for(splits["train"])
    y_val = labels_for(splits["val"])

    base_val = load_base_split(base_root, dataset, "val")
    base_final = load_base_split(base_root, dataset, "final_test")
    val_ids = np.asarray([str(row["sample_id"]) for row in splits["val"]])
    final_ids = np.asarray([str(row["sample_id"]) for row in splits["final_test"]])
    if list(base_val["sample_ids"].astype(str)) != list(val_ids):
        raise RuntimeError(f"{dataset} val ids mismatch against base bank.")
    if list(base_final["sample_ids"].astype(str)) != list(final_ids):
        raise RuntimeError(f"{dataset} final_test ids mismatch against base bank.")

    num_classes = int(base_val["encoder_probs"].shape[1])
    adapter = fit_adapter(
        x_train,
        y_train,
        x_val,
        y_val,
        x_final,
        csv_floats(args.c_grid),
        num_classes,
        int(seed) + int(args.seed_offset),
    )
    fusion = select_fusion(
        np.asarray(base_val["encoder_probs"], dtype=np.float64),
        adapter["val_prob"],
        y_val,
        csv_floats(args.alpha_grid),
        float(args.min_delta_vs_base),
    )
    alpha = float(fusion["selected"]["alpha"])
    final_prob = (1.0 - alpha) * np.asarray(base_final["encoder_probs"], dtype=np.float64) + alpha * adapter["final_prob"]
    final_prob = final_prob / np.clip(final_prob.sum(axis=1, keepdims=True), 1e-12, None)
    val_prob = fusion["selected"]["val_prob"]

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "val.npz",
        sample_ids=val_ids,
        encoder_pred=np.argmax(val_prob, axis=1).astype(np.int64),
        encoder_probs=val_prob.astype(np.float32),
        y_true=y_val.astype(np.int64),
    )
    np.savez(
        out_dir / "final_test.npz",
        sample_ids=final_ids,
        encoder_pred=np.argmax(final_prob, axis=1).astype(np.int64),
        encoder_probs=final_prob.astype(np.float32),
    )

    base_meta_path = base_root / dataset / "metadata.json"
    base_meta = json.loads(base_meta_path.read_text(encoding="utf-8"))
    metadata = {
        "method": "ttca_general_adapter_v1_strict_encoder_bank",
        "dataset": dataset,
        "seed": int(seed),
        "class_names": list(base_meta.get("class_names", [])),
        "strict_protocol": copy_strict_protocol(base_meta, Path(args.strict_manifest), manifest, dataset),
        "files": {"val": "val.npz", "final_test": "final_test.npz"},
        "sizes": {"train": len(splits["train"]), "val": len(splits["val"]), "final_test": len(splits["final_test"])},
        "label_policy": {"val_contains_y_true": True, "final_test_contains_y_true": False},
        "model": {
            "base_bank_root": str(base_root),
            "base_encoder": "ttca_expdoc_patch_summary",
            "adapter": "deterministic_stats_frequency_logreg",
            "feature_dim": int(x_train.shape[1]),
            "selected_C": float(adapter["C"]),
            "selected_alpha_adapter_weight": alpha,
            "selection_split": "val",
            "selection_metric": "macro_f1",
            "min_delta_vs_base": float(args.min_delta_vs_base),
        },
        "adapter_grid": adapter["grid"],
        "fusion_grid": fusion["grid"],
        "base_val_metrics": fusion["base"],
        "adapter_val_metrics": adapter["row"],
        "selected_val_metrics": fusion["selected"]["row"],
        "no_peeking_flags": {
            "uses_final_test_for_training": False,
            "uses_final_test_for_hyperparameter_selection": False,
            "final_test_labels_exported": False,
        },
    }
    write_json(out_dir / "metadata.json", metadata)
    return {
        "dataset": dataset,
        "seed": int(seed),
        "base_val_f1": float(fusion["base"]["f1_macro"]),
        "adapter_val_f1": float(adapter["row"]["f1_macro"]),
        "selected_val_f1": float(fusion["selected"]["row"]["f1_macro"]),
        "selected_alpha": alpha,
        "selected_C": float(adapter["C"]),
        "feature_dim": int(x_train.shape[1]),
        "out_dir": str(out_dir),
    }


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.strict_manifest)
    manifest = load_manifest(manifest_path)
    datasets = split_csv(args.datasets)
    seeds = [int(seed) for seed in split_csv(args.seeds)]
    rows = []
    for seed in seeds:
        for dataset in datasets:
            row = process_dataset(args, manifest, dataset, seed)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=True), flush=True)
    summary_root = Path(args.summary_root) if args.summary_root else Path(args.clean_root) / "ttca_general_adapter_v1_logs"
    summary = {
        "method": "run_ttca_general_adapter_bank",
        "status": "ok",
        "strict_manifest": str(manifest_path.resolve()),
        "strict_manifest_sha256": manifest_hash(manifest_path),
        "datasets": datasets,
        "seeds": seeds,
        "rows": rows,
        "no_peeking_flags": {
            "uses_final_test_for_training": False,
            "uses_final_test_for_hyperparameter_selection": False,
            "exports_final_test_labels": False,
        },
    }
    write_json(summary_root / "summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
