from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle as pkl
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

try:
    from .common import LABEL_NAMES, REPO_ROOT, SE_JSONL, read_jsonl, write_json
    from .event_sync import (
        CONFIDENCE_LEVELS,
        DIRECTION_HINTS,
        EVENT_TYPES,
        EVIDENCE_SOURCES,
        HORIZONS,
        POLARITIES,
        RELEVANCE_LEVELS,
        TICKER_SPECIFICITIES,
        build_event_timeline,
    )
except ImportError:
    from common import LABEL_NAMES, REPO_ROOT, SE_JSONL, read_jsonl, write_json
    from event_sync import (
        CONFIDENCE_LEVELS,
        DIRECTION_HINTS,
        EVENT_TYPES,
        EVIDENCE_SOURCES,
        HORIZONS,
        POLARITIES,
        RELEVANCE_LEVELS,
        TICKER_SPECIFICITIES,
        build_event_timeline,
    )

PRICE_FEATURES = (
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "return_1d",
    "volatility_5d",
    "volume_zscore_20d",
)
TIMECAP_FINANCE_DATASETS = ("finance_sp500", "finance_nikkei")
TIMECAP_WEATHER_DATASETS = ("weather_ny", "weather_sf", "weather_hs")
TIMECAP_HEALTHCARE_DATASETS = ("healthcare_mortality", "healthcare_positive")
TIMECAP_DATASETS = (*TIMECAP_FINANCE_DATASETS, *TIMECAP_WEATHER_DATASETS, *TIMECAP_HEALTHCARE_DATASETS)
TIMECAP_FINANCE_FEATURES = (
    "sp500",
    "vix",
    "nikkei_225",
    "ftse_100",
    "gold_futures",
    "crude_oil_futures",
    "eur_usd",
    "usd_jpy",
    "usd_cny",
)
TIMECAP_FINANCE_LABEL_NAMES = ("decrease", "neutral", "increase")
TIMECAP_WEATHER_FEATURES = ("temperature", "dew_point", "humidity", "wind_speed", "pressure")
TIMECAP_WEATHER_LABEL_NAMES = ("not rain", "rain")
TIMECAP_HEALTHCARE_FEATURES = {
    "mortality": ("ili_activity", "positive_rate", "hospitalization_rate", "mortality_rate"),
    "positive": (
        "ili_activity",
        "positive_rate",
        "hospitalization_rate",
        "mortality_rate",
        "specimen_count",
        "visit_count",
    ),
}
TIMECAP_HEALTHCARE_LABEL_NAMES = ("not exceed", "exceed")
EVIDENCE_FEATURES = (
    "price_momentum_20d",
    "price_momentum_5d",
    "volatility_5d",
    "volume_zscore_20d",
    "news_attention",
)
LEVELS = ("low", "mid", "high")
TRENDS = ("falling", "stable", "rising")
SUPPORTS = ("down", "stable", "up")
STRENGTHS = ("low", "medium", "high")
UNCERTAINTIES = ("low", "medium", "high")


def parse_args():
    parser = argparse.ArgumentParser(description="Train a structured-only TimeCAP multimodal model.")
    parser.add_argument("--input", default=str(SE_JSONL))
    parser.add_argument(
        "--output_root",
        default=None,
        help=(
            "Output root. Defaults to runs_timecap_ttca for original TimeCAP datasets and "
            "runs_fnspid_structured for FNSPID inputs."
        ),
    )
    parser.add_argument("--run_name", default=None)
    parser.add_argument(
        "--timecap_dataset",
        choices=["none", *TIMECAP_DATASETS],
        default="none",
        help="Use an original TimeCAP dataset instead of --input JSONL.",
    )
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument(
        "--strict_manifest",
        default=None,
        help=(
            "Optional strict TTCA manifest. When set for a TimeCAP dataset, only "
            "protocol train/val/final_test or train/calib/dev rows are loaded with "
            "final_test excluded from encoder training and checkpoint selection."
        ),
    )
    parser.add_argument(
        "--strict_bank_root",
        default=None,
        help="Optional root where strict val/final_test encoder predictions are exported.",
    )
    parser.add_argument(
        "--development_only",
        action="store_true",
        default=False,
        help=(
            "Strict train/validation development mode. Requires --strict_manifest, removes all mapped test "
            "records before dataset construction, and forbids --strict_bank_root."
        ),
    )
    parser.add_argument("--evidence_mode", choices=["structured", "none"], default="structured")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--price_features",
        default="all",
        help="Comma-separated price feature subset, or 'all'. Example: return_1d",
    )
    parser.add_argument(
        "--timeseries_tokenizer",
        choices=["daily", "patch", "phase"],
        default=None,
        help=(
            "daily: one token per time step; patch: sliding-window patch tokens; "
            "phase: periodic phase-grouped tokens. Patch and phase are separate time-series entry points."
        ),
    )
    parser.add_argument(
        "--multi_timeseries_tokenizers",
        default="",
        help=(
            "Comma-separated time-series branches for token_transformer fusion, e.g. patch,daily. "
            "Empty keeps the single --timeseries_tokenizer path."
        ),
    )
    parser.add_argument(
        "--patch_encoder",
        choices=["daily", "patch", "phase"],
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--patch_len", type=int, default=16, help="Window length used only when --timeseries_tokenizer patch.")
    parser.add_argument("--patch_stride", type=int, default=8, help="Stride used only when --timeseries_tokenizer patch.")
    parser.add_argument("--phase_period", type=int, default=5, help="Period used only when --timeseries_tokenizer phase.")
    parser.add_argument(
        "--frequency_mode",
        choices=["none", "append"],
        default="none",
        help="Append an FFT-magnitude frequency embedding as a third modality.",
    )
    parser.add_argument(
        "--fusion_mode",
        choices=["append", "gated_append", "sigmoid_gated_append", "token_transformer", "branch_average", "branch_residual"],
        default="append",
        help=(
            "append: raw concatenation; gated_append: softmax modality competition; "
            "sigmoid_gated_append: Gated-Attention-inspired independent sigmoid gates; "
            "token_transformer: convert each branch embedding into a modality token and fuse with a small Transformer; "
            "branch_average: independently supervise branches and average their logits; "
            "branch_residual: supervise each branch and add task-level residual logits to a patch anchor."
        ),
    )
    parser.add_argument(
        "--branch_aux_lambda",
        type=float,
        default=0.0,
        help="Auxiliary classification loss for active branch heads in branch_residual mode.",
    )
    parser.add_argument(
        "--branch_diversity_lambda",
        type=float,
        default=0.0,
        help="Residual cosine-correlation penalty in branch_residual mode.",
    )
    parser.add_argument(
        "--branch_alpha_mode",
        choices=["fixed", "learned"],
        default="learned",
        help="Use unit residual coefficients or learn non-negative task-level class coefficients.",
    )
    parser.add_argument(
        "--branch_residual_scale",
        type=float,
        default=1.0,
        help="Fixed global scale applied to auxiliary branch residual logits.",
    )
    parser.add_argument("--branch_null_reference", action="store_true",
                        help="Subtract the residual head response to a zero auxiliary embedding.")
    parser.add_argument(
        "--gate_sparsity_lambda",
        type=float,
        default=0.0,
        help="Optional mean-gate penalty for sigmoid_gated_append. Keeps default runs loss-identical.",
    )
    parser.add_argument(
        "--gate_context",
        choices=["self", "global"],
        default="self",
        help="Gate scorer input: each modality alone, or modality plus global multimodal context.",
    )
    parser.add_argument(
        "--gate_init_bias",
        type=float,
        default=0.0,
        help="Initial bias for gate logits. Positive values keep sigmoid gates more open at startup.",
    )
    parser.add_argument(
        "--gate_floor",
        type=float,
        default=0.0,
        help="Minimum retained gate weight. For sigmoid gates this prevents complete modality shutdown.",
    )
    parser.add_argument(
        "--event_mode",
        choices=["none", "timeline"],
        default="none",
        help="timeline appends pooled daily news/event embeddings.",
    )
    parser.add_argument(
        "--event_text_embedding_path",
        default=None,
        help="Optional .npz built by build_qwen_text_embeddings.py; adds event text embeddings to timeline event tokens.",
    )
    parser.add_argument(
        "--event_text_embedding_dim",
        type=int,
        default=0,
        help="Detected automatically from --event_text_embedding_path; override only for custom embedding banks.",
    )
    parser.add_argument(
        "--summary_text_mode",
        choices=["none", "append"],
        default="none",
        help="Append frozen TimeCAP GPT-summary embeddings as a text modality.",
    )
    parser.add_argument(
        "--summary_text_embedding_path",
        default=None,
        help="Optional .npz built by build_timecap_summary_embeddings.py.",
    )
    parser.add_argument(
        "--summary_text_embedding_dim",
        type=int,
        default=0,
        help="Detected automatically from --summary_text_embedding_path; override only for custom embedding banks.",
    )
    parser.add_argument(
        "--event_context_mode",
        choices=["none", "append"],
        default="none",
        help="Append controlled event-context features as a train-time modality.",
    )
    parser.add_argument(
        "--event_context_path",
        default=None,
        help="Optional .npz built by build_timecap_finance_controlled_events.py.",
    )
    parser.add_argument(
        "--event_context_dim",
        type=int,
        default=0,
        help="Detected automatically from --event_context_path; override only for custom feature banks.",
    )
    parser.add_argument(
        "--allow_external_overlap",
        action="store_true",
        default=False,
        help="Allow structured evidence and event timeline to be used together for ablations only.",
    )
    parser.add_argument("--loss_type", choices=["weighted", "naive"], default="weighted")
    parser.add_argument("--grad_clip", type=float, default=4.0)
    parser.add_argument(
        "--init_checkpoint",
        default=None,
        help="Optional model checkpoint to initialize matching parameters from.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    args = parser.parse_args()
    if args.timeseries_tokenizer is None:
        args.timeseries_tokenizer = args.patch_encoder or "daily"
    elif args.patch_encoder is not None and args.patch_encoder != args.timeseries_tokenizer:
        raise ValueError("--timeseries_tokenizer and deprecated --patch_encoder disagree.")
    multi_tokenizers = [part.strip() for part in str(args.multi_timeseries_tokenizers).split(",") if part.strip()]
    invalid_multi_tokenizers = [name for name in multi_tokenizers if name not in {"daily", "patch"}]
    if invalid_multi_tokenizers:
        raise ValueError(
            "--multi_timeseries_tokenizers currently supports only daily,patch branches; "
            f"got {invalid_multi_tokenizers}."
        )
    if len(set(multi_tokenizers)) != len(multi_tokenizers):
        raise ValueError(f"Duplicate tokenizer in --multi_timeseries_tokenizers={args.multi_timeseries_tokenizers!r}")
    args.multi_timeseries_tokenizers = ",".join(multi_tokenizers)
    # Deprecated compatibility alias for older scripts/checkpoints. New code and
    # summaries should use timeseries_tokenizer.
    args.patch_encoder = args.timeseries_tokenizer
    return args


def parse_price_features(value: str, valid_features: tuple[str, ...] = PRICE_FEATURES) -> tuple[str, ...]:
    if value == "all":
        return valid_features
    selected = tuple(part.strip() for part in value.split(",") if part.strip())
    if not selected:
        raise ValueError("--price_features must contain at least one feature.")
    invalid = [feature for feature in selected if feature not in valid_features]
    if invalid:
        raise ValueError(f"Unknown price feature(s): {invalid}. Valid features: {list(valid_features)}")
    if len(set(selected)) != len(selected):
        raise ValueError(f"Duplicate price feature in --price_features={value!r}")
    return selected


def timecap_split_for_position(position: int, data_size: int) -> str:
    num_train = int(data_size * 0.6)
    num_test = int(data_size * 0.2)
    num_val = data_size - num_train - num_test
    if position < num_train:
        return "train"
    if position < num_train + num_val:
        return "val"
    return "test"


def timecap_weather_split_for_position(position: int, data_size: int, seq_len_day: int = 1) -> str:
    num_train = int(data_size * 0.6)
    num_test = int(data_size * 0.2)
    num_val = data_size - num_train - num_test
    if position < num_train - seq_len_day:
        return "train"
    if position < num_train + num_val - seq_len_day:
        return "val"
    return "test"


def format_timecap_date(value) -> str:
    if hasattr(value, "date"):
        return value.date().isoformat()
    text = str(value)
    return text[:10] if text else ""


def dummy_evidence_state() -> dict:
    return {
        "uncertainty": "medium",
        "evidence": [
            {
                "feature": "price_momentum_20d",
                "level": "mid",
                "trend": "stable",
                "support": "stable",
                "strength": "low",
                "value": 0.0,
            }
        ],
    }


def load_timecap_finance_records(dataset: str, data_root: str | Path) -> list[dict]:
    if dataset not in TIMECAP_FINANCE_DATASETS:
        raise ValueError(f"Unsupported TimeCAP dataset for this adapter: {dataset}")

    indicator = dataset.split("_", 1)[1]
    root = Path(data_root) / "finance"
    indices = list(pkl.load((root / "indices.pkl").open("rb")))
    raw_time_series = pkl.load((root / "time_series.pkl").open("rb"))
    labels = list(pkl.load((root / f"labels_{indicator}.pkl").open("rb")))

    data_size = len(indices)
    if len(labels) != data_size:
        raise ValueError(f"{dataset} labels length {len(labels)} != indices length {data_size}")

    numeric = np.asarray(raw_time_series[:, 1:], dtype=np.float32)
    dates = [format_timecap_date(value) for value in raw_time_series[:, 0]]
    seq_len = 20
    if numeric.shape[1] != len(TIMECAP_FINANCE_FEATURES):
        raise ValueError(
            f"Expected {len(TIMECAP_FINANCE_FEATURES)} finance features, got {numeric.shape[1]}"
        )
    if numeric.shape[0] < data_size + seq_len:
        raise ValueError(f"Short finance time_series: need at least {data_size + seq_len}, got {numeric.shape[0]}")

    records = []
    for position in range(data_size):
        sample_key = int(indices[position])
        window = numeric[position : position + seq_len]
        x_price = []
        for offset, values in enumerate(window):
            row = {"date": dates[position + offset]}
            row.update({feature: float(values[idx]) for idx, feature in enumerate(TIMECAP_FINANCE_FEATURES)})
            x_price.append(row)

        label_id = int(labels[position])
        if label_id < 0 or label_id >= len(TIMECAP_FINANCE_LABEL_NAMES):
            raise ValueError(f"Unexpected {dataset} label id at position {position}: {label_id}")

        record = {
            "sample_id": f"{dataset}_{sample_key}",
            "source": "timecap_finance",
            "timecap_dataset": dataset,
            "ticker": indicator,
            "split": timecap_split_for_position(position, data_size),
            "label_id": label_id,
            "label": TIMECAP_FINANCE_LABEL_NAMES[label_id],
            "prediction_date": dates[position + seq_len],
            "history_window_start": dates[position],
            "history_window_end": dates[position + seq_len - 1],
            "x_price": x_price,
            "evidence_state": dummy_evidence_state(),
            "news_texts": [],
            "event_evidence": {"events": []},
        }
        record["event_timeline"] = build_event_timeline(record)
        records.append(record)

    return records


def load_timecap_weather_records(dataset: str, data_root: str | Path) -> list[dict]:
    if dataset not in TIMECAP_WEATHER_DATASETS:
        raise ValueError(f"Unsupported TimeCAP weather dataset: {dataset}")

    city = dataset.split("_", 1)[1]
    root = Path(data_root) / "weather"
    indices = list(pkl.load((root / "indices.pkl").open("rb")))
    time_series = np.asarray(pkl.load((root / f"time_series_{city}.pkl").open("rb")), dtype=np.float32)
    rain = list(pkl.load((root / f"rain_{city}.pkl").open("rb")))
    dates = None
    dates_path = root / "dates.pkl"
    if dates_path.exists():
        dates = list(pkl.load(dates_path.open("rb")))

    data_size = len(indices)
    seq_len = 24
    seq_len_day = seq_len // 24
    if len(rain) != data_size:
        raise ValueError(f"{dataset} labels length {len(rain)} != indices length {data_size}")
    if time_series.shape[1] != len(TIMECAP_WEATHER_FEATURES):
        raise ValueError(
            f"Expected {len(TIMECAP_WEATHER_FEATURES)} weather features, got {time_series.shape[1]}"
        )

    records = []
    for position in range(max(0, data_size - seq_len_day)):
        sample_key = int(indices[position])
        window = time_series[sample_key : sample_key + seq_len]
        if window.shape[0] != seq_len:
            continue
        x_price = []
        for offset, values in enumerate(window):
            absolute_idx = sample_key + offset
            date_value = format_timecap_date(dates[absolute_idx]) if dates is not None and absolute_idx < len(dates) else str(absolute_idx)
            row = {"date": date_value}
            row.update({feature: float(values[idx]) for idx, feature in enumerate(TIMECAP_WEATHER_FEATURES)})
            x_price.append(row)

        label_position = position + seq_len_day
        label_id = int(bool(rain[label_position]))
        record = {
            "sample_id": f"{dataset}_{sample_key}",
            "source": "timecap_weather",
            "timecap_dataset": dataset,
            "ticker": city,
            "split": timecap_weather_split_for_position(position, data_size, seq_len_day=seq_len_day),
            "label_id": label_id,
            "label": TIMECAP_WEATHER_LABEL_NAMES[label_id],
            "prediction_date": str(indices[label_position]) if label_position < len(indices) else str(sample_key + seq_len),
            "history_window_start": x_price[0]["date"],
            "history_window_end": x_price[-1]["date"],
            "x_price": x_price,
            "evidence_state": dummy_evidence_state(),
            "news_texts": [],
            "event_evidence": {"events": []},
        }
        record["event_timeline"] = build_event_timeline(record)
        records.append(record)

    return records


def load_timecap_healthcare_records(dataset: str, data_root: str | Path) -> list[dict]:
    if dataset not in TIMECAP_HEALTHCARE_DATASETS:
        raise ValueError(f"Unsupported TimeCAP healthcare dataset: {dataset}")

    indicator = dataset.split("_", 1)[1]
    root = Path(data_root) / "healthcare"
    indices = list(pkl.load((root / f"indices_{indicator}.pkl").open("rb")))
    raw_time_series = pkl.load((root / f"time_series_{indicator}.pkl").open("rb"))
    labels = list(pkl.load((root / f"labels_{indicator}.pkl").open("rb")))
    raw_array = np.asarray(raw_time_series)
    numeric = np.asarray(raw_array[:, 1:], dtype=np.float32)
    dates = [format_timecap_date(value) for value in raw_array[:, 0]]
    feature_names = TIMECAP_HEALTHCARE_FEATURES[indicator]
    seq_len = 20

    data_size = len(indices)
    if len(labels) != data_size:
        raise ValueError(f"{dataset} labels length {len(labels)} != indices length {data_size}")
    if numeric.shape[1] != len(feature_names):
        raise ValueError(f"Expected {len(feature_names)} healthcare features, got {numeric.shape[1]}")

    records = []
    for position in range(data_size):
        sample_key = int(indices[position])
        window = numeric[position : position + seq_len]
        if window.shape[0] != seq_len:
            continue
        x_price = []
        for offset, values in enumerate(window):
            row = {"date": dates[position + offset] if position + offset < len(dates) else str(position + offset)}
            row.update({feature: float(values[idx]) for idx, feature in enumerate(feature_names)})
            x_price.append(row)

        label_id = int(bool(labels[position]))
        record = {
            "sample_id": f"{dataset}_{sample_key}",
            "source": "timecap_healthcare",
            "timecap_dataset": dataset,
            "ticker": indicator,
            "split": timecap_split_for_position(position, data_size),
            "label_id": label_id,
            "label": TIMECAP_HEALTHCARE_LABEL_NAMES[label_id],
            "prediction_date": dates[position + seq_len] if position + seq_len < len(dates) else str(position + seq_len),
            "history_window_start": x_price[0]["date"],
            "history_window_end": x_price[-1]["date"],
            "x_price": x_price,
            "evidence_state": dummy_evidence_state(),
            "news_texts": [],
            "event_evidence": {"events": []},
        }
        record["event_timeline"] = build_event_timeline(record)
        records.append(record)

    return records


def timecap_dataset_metadata(dataset: str) -> dict:
    if dataset in TIMECAP_FINANCE_DATASETS:
        return {
            "type": "timecap_finance",
            "price_features": TIMECAP_FINANCE_FEATURES,
            "class_names": TIMECAP_FINANCE_LABEL_NAMES,
            "loader": load_timecap_finance_records,
        }
    if dataset in TIMECAP_WEATHER_DATASETS:
        return {
            "type": "timecap_weather",
            "price_features": TIMECAP_WEATHER_FEATURES,
            "class_names": TIMECAP_WEATHER_LABEL_NAMES,
            "loader": load_timecap_weather_records,
        }
    if dataset in TIMECAP_HEALTHCARE_DATASETS:
        indicator = dataset.split("_", 1)[1]
        return {
            "type": "timecap_healthcare",
            "price_features": TIMECAP_HEALTHCARE_FEATURES[indicator],
            "class_names": TIMECAP_HEALTHCARE_LABEL_NAMES,
            "loader": load_timecap_healthcare_records,
        }
    raise ValueError(f"Unsupported TimeCAP dataset: {dataset}")


def load_timecap_records(dataset: str, data_root: str | Path) -> tuple[list[dict], dict]:
    meta = timecap_dataset_metadata(dataset)
    records = meta["loader"](dataset, data_root)
    return records, meta


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_order_key(row: dict) -> tuple[float, str]:
    try:
        order_value = float(row.get("order_value", 0.0))
    except (TypeError, ValueError):
        order_value = 0.0
    return order_value, str(row.get("sample_id", ""))


def apply_strict_manifest_splits(
    records: list[dict],
    dataset: str,
    manifest_path: str | None,
) -> tuple[list[dict], dict]:
    if not manifest_path:
        return records, {"enabled": False}
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Strict manifest must be a JSON object: {path}")
    if manifest.get("status") != "ok":
        raise RuntimeError(f"Strict manifest is not ok: status={manifest.get('status')!r}")
    if dataset not in set(manifest.get("datasets", [])):
        raise ValueError(f"Dataset {dataset!r} is not listed in strict manifest {path}")
    flags = manifest.get("no_peeking_flags", {})
    if flags.get("original_test_preserved") is not True:
        raise RuntimeError("Strict manifest does not certify original-test preservation.")
    if flags.get("final_test_not_used_for_tuning") is not True:
        raise RuntimeError("Strict manifest does not certify final_test exclusion from tuning.")

    records_by_id: dict[str, dict] = {}
    duplicate_ids = []
    for record in records:
        sample_id = str(record.get("sample_id", ""))
        if sample_id in records_by_id:
            duplicate_ids.append(sample_id)
        records_by_id[sample_id] = record
    if duplicate_ids:
        raise RuntimeError(f"Duplicate sample_id values in {dataset}: {duplicate_ids[:5]}")

    protocol = str(manifest.get("protocol", ""))
    if protocol == "ttca_original_split_single_val_v1":
        split_map = {"train": "train", "val": "val", "final_test": "test"}
        required_splits = ("train", "val", "final_test")
        skipped_splits: set[str] = set()
        split_mapping = {"train": "train", "val": "val", "final_test": "test"}
        strict_scope = "original_single_val_final_test_bank"
    else:
        split_map = {"train": "train", "calib": "val", "dev": "test"}
        required_splits = ("train", "calib", "dev", "final_test")
        skipped_splits = {"final_test"}
        split_mapping = {"train": "train", "calib": "val", "dev": "test", "final_test": "excluded"}
        strict_scope = "dev_encoder"
    out: list[dict] = []
    missing: list[str] = []
    split_counts = {key: 0 for key in required_splits}
    original_split_counts: Counter[str] = Counter()
    seen_ids: set[str] = set()
    manifest_rows = sorted(
        (row for row in manifest.get("samples", []) if row.get("dataset") == dataset),
        key=manifest_order_key,
    )
    for row in manifest_rows:
        protocol_split = str(row.get("protocol_split", ""))
        sample_id = str(row.get("sample_id", ""))
        if protocol_split in split_counts:
            split_counts[protocol_split] += 1
        if protocol_split in skipped_splits:
            continue
        if protocol_split not in split_map:
            raise ValueError(f"Unsupported protocol split {protocol_split!r} for sample_id={sample_id!r}")
        source = records_by_id.get(sample_id)
        if source is None:
            missing.append(sample_id)
            continue
        if sample_id in seen_ids:
            raise RuntimeError(f"Sample {sample_id!r} appears multiple times in train/calib/dev manifest rows.")
        seen_ids.add(sample_id)
        item = dict(source)
        item["original_split"] = str(source.get("split", ""))
        item["protocol_split"] = protocol_split
        item["split"] = split_map[protocol_split]
        original_split_counts[item["original_split"]] += 1
        out.append(item)
    if missing:
        raise RuntimeError(f"Strict manifest rows missing from {dataset} local records: {missing[:10]}")
    if not out:
        raise RuntimeError(f"Strict manifest produced no usable rows for {dataset}.")
    if any(split_counts[key] <= 0 for key in required_splits):
        raise RuntimeError(f"Strict manifest has empty required split for {dataset}: {split_counts}")

    return out, {
        "enabled": True,
        "protocol": manifest.get("protocol"),
        "strict_manifest": str(path),
        "strict_manifest_sha256": file_sha256(path),
        "dataset": dataset,
        "source_manifest_status": manifest.get("status"),
        "split_mapping": split_mapping,
        "protocol_split_counts": split_counts,
        "loaded_record_count": len(out),
        "training_record_count": sum(1 for row in out if row["split"] == "train"),
        "checkpoint_selection_record_count": sum(1 for row in out if row["split"] == "val"),
        "heldout_record_count": sum(1 for row in out if row["split"] == "test"),
        "strict_scope": strict_scope,
        "final_test_excluded_from_encoder_training": True,
        "final_test_excluded_from_checkpoint_selection": True,
        "original_split_counts_in_loaded_rows": dict(original_split_counts),
        "no_peeking_flags": {
            "uses_original_test_for_training": False,
            "uses_original_test_for_checkpoint_selection": False,
            "uses_original_test_for_hyperparameter_selection": False,
            "final_test_labels_used_only_by_locked_final_evaluator": True,
        },
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment; refusing to fall back to CPU.")
    return torch.device("cuda")


def safe_stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(values, axis=0).astype(np.float32)
    std = np.nanstd(values, axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def build_vocabs() -> dict[str, dict[str, int]]:
    return {
        "feature": {name: idx for idx, name in enumerate(EVIDENCE_FEATURES)},
        "level": {name: idx for idx, name in enumerate(LEVELS)},
        "trend": {name: idx for idx, name in enumerate(TRENDS)},
        "support": {name: idx for idx, name in enumerate(SUPPORTS)},
        "strength": {name: idx for idx, name in enumerate(STRENGTHS)},
        "uncertainty": {name: idx for idx, name in enumerate(UNCERTAINTIES)},
        "event_type": {name: idx for idx, name in enumerate(EVENT_TYPES)},
        "event_direction": {name: idx for idx, name in enumerate(DIRECTION_HINTS)},
        "event_polarity": {name: idx for idx, name in enumerate(POLARITIES)},
        "event_horizon": {name: idx for idx, name in enumerate(HORIZONS)},
        "event_specificity": {name: idx for idx, name in enumerate(TICKER_SPECIFICITIES)},
        "event_relevance": {name: idx for idx, name in enumerate(RELEVANCE_LEVELS)},
        "event_confidence": {name: idx for idx, name in enumerate(CONFIDENCE_LEVELS)},
        "event_source": {name: idx for idx, name in enumerate(EVIDENCE_SOURCES)},
    }


def record_to_price(record: dict, price_features: tuple[str, ...]) -> np.ndarray:
    rows = []
    for row in record["x_price"]:
        rows.append([float(row.get(feature, 0.0) or 0.0) for feature in price_features])
    return np.asarray(rows, dtype=np.float32)


def record_to_evidence(record: dict, vocabs: dict[str, dict[str, int]], top_k: int) -> dict[str, np.ndarray]:
    rows = record["evidence_state"]["evidence"][:top_k]
    feature = np.zeros(top_k, dtype=np.int64)
    level = np.zeros(top_k, dtype=np.int64)
    trend = np.zeros(top_k, dtype=np.int64)
    support = np.zeros(top_k, dtype=np.int64)
    strength = np.zeros(top_k, dtype=np.int64)
    numeric = np.zeros((top_k, 1), dtype=np.float32)
    mask = np.zeros(top_k, dtype=np.bool_)
    for idx, row in enumerate(rows):
        feature[idx] = vocabs["feature"].get(row.get("feature"), 0)
        level[idx] = vocabs["level"].get(row.get("level"), 1)
        trend[idx] = vocabs["trend"].get(row.get("trend"), 1)
        support[idx] = vocabs["support"].get(row.get("support"), 1)
        strength[idx] = vocabs["strength"].get(row.get("strength"), 0)
        numeric[idx, 0] = float(row.get("value", 0.0) or 0.0)
        mask[idx] = True
    uncertainty = vocabs["uncertainty"].get(record["evidence_state"].get("uncertainty", "medium"), 1)
    return {
        "feature": feature,
        "level": level,
        "trend": trend,
        "support": support,
        "strength": strength,
        "numeric": numeric,
        "mask": mask,
        "uncertainty": np.asarray(uncertainty, dtype=np.int64),
    }


def timeline_for_record(record: dict) -> dict:
    timeline = record.get("event_timeline")
    if isinstance(timeline, dict) and isinstance(timeline.get("days"), list):
        return timeline
    return build_event_timeline(record)


def record_to_events(
    record: dict,
    vocabs: dict[str, dict[str, int]],
    seq_len: int = 20,
) -> dict[str, np.ndarray]:
    timeline = timeline_for_record(record)
    days = timeline.get("days", [])
    if not isinstance(days, list):
        days = []
    if len(days) < seq_len:
        dates = [str(row.get("date", "")) for row in record.get("x_price", [])]
        existing = {str(day.get("date", "")): day for day in days if isinstance(day, dict)}
        days = [existing.get(date, {"date": date, "event_count": 0, "dominant": {"event_type": "no_event"}}) for date in dates]
    days = days[-seq_len:]
    if len(days) < seq_len:
        pad = [{"date": "", "event_count": 0, "dominant": {"event_type": "no_event"}} for _ in range(seq_len - len(days))]
        days = pad + days

    event_type = np.zeros(seq_len, dtype=np.int64)
    direction = np.zeros(seq_len, dtype=np.int64)
    polarity = np.zeros(seq_len, dtype=np.int64)
    horizon = np.zeros(seq_len, dtype=np.int64)
    specificity = np.zeros(seq_len, dtype=np.int64)
    relevance = np.zeros(seq_len, dtype=np.int64)
    confidence = np.zeros(seq_len, dtype=np.int64)
    source = np.zeros(seq_len, dtype=np.int64)
    numeric = np.zeros((seq_len, 1), dtype=np.float32)
    mask = np.zeros(seq_len, dtype=np.bool_)

    for idx, day in enumerate(days):
        if not isinstance(day, dict):
            continue
        dominant = day.get("dominant", {})
        if not isinstance(dominant, dict):
            dominant = {"event_type": "no_event"}
        event_type[idx] = vocabs["event_type"].get(dominant.get("event_type", "no_event"), 0)
        direction[idx] = vocabs["event_direction"].get(dominant.get("direction_hint", "unknown"), vocabs["event_direction"]["unknown"])
        polarity[idx] = vocabs["event_polarity"].get(dominant.get("polarity", "unknown"), vocabs["event_polarity"]["unknown"])
        horizon[idx] = vocabs["event_horizon"].get(dominant.get("horizon", "unknown"), vocabs["event_horizon"]["unknown"])
        specificity[idx] = vocabs["event_specificity"].get(dominant.get("ticker_specificity", "unknown"), vocabs["event_specificity"]["unknown"])
        relevance[idx] = vocabs["event_relevance"].get(dominant.get("relevance", "none"), vocabs["event_relevance"]["none"])
        confidence[idx] = vocabs["event_confidence"].get(dominant.get("confidence", "low"), vocabs["event_confidence"]["low"])
        source[idx] = vocabs["event_source"].get(dominant.get("evidence_source", "none"), vocabs["event_source"]["none"])
        event_count = float(day.get("event_count", 0) or 0.0)
        numeric[idx, 0] = event_count
        mask[idx] = event_count > 0.0

    return {
        "event_type": event_type,
        "direction": direction,
        "polarity": polarity,
        "horizon": horizon,
        "specificity": specificity,
        "relevance": relevance,
        "confidence": confidence,
        "source": source,
        "numeric": numeric,
        "mask": mask,
    }


class FNSPIDStructuredDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        split: str,
        price_mean: np.ndarray,
        price_std: np.ndarray,
        evidence_mean: np.ndarray,
        evidence_std: np.ndarray,
        event_mean: np.ndarray,
        event_std: np.ndarray,
        top_k: int,
        vocabs: dict[str, dict[str, int]],
        price_features: tuple[str, ...],
        event_text_embeddings: dict[str, np.ndarray] | None = None,
        event_text_dim: int = 0,
        summary_text_embeddings: dict[str, np.ndarray] | None = None,
        summary_text_dim: int = 0,
        event_context_features: dict[str, np.ndarray] | None = None,
        event_context_dim: int = 0,
        event_context_mean: np.ndarray | None = None,
        event_context_std: np.ndarray | None = None,
        class_names: tuple[str, ...] | list[str] = LABEL_NAMES,
    ):
        self.records = [row for row in records if row["split"] == split]
        self.split = split
        self.price_mean = price_mean
        self.price_std = price_std
        self.evidence_mean = evidence_mean
        self.evidence_std = evidence_std
        self.event_mean = event_mean
        self.event_std = event_std
        self.top_k = top_k
        self.vocabs = vocabs
        self.price_features = price_features
        self.event_text_embeddings = event_text_embeddings or {}
        self.event_text_dim = int(event_text_dim or 0)
        self.summary_text_embeddings = summary_text_embeddings or {}
        self.summary_text_dim = int(summary_text_dim or 0)
        self.event_context_features = event_context_features or {}
        self.event_context_dim = int(event_context_dim or 0)
        self.event_context_mean = (
            np.asarray(event_context_mean, dtype=np.float32)
            if event_context_mean is not None
            else np.zeros((self.event_context_dim,), dtype=np.float32)
        )
        self.event_context_std = (
            np.asarray(event_context_std, dtype=np.float32)
            if event_context_std is not None
            else np.ones((self.event_context_dim,), dtype=np.float32)
        )
        self.class_names = list(class_names)
        self.class_freq = np.asarray(
            [Counter(row["label_id"] for row in self.records).get(i, 0) for i in range(len(self.class_names))],
            dtype=np.int64,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        record = self.records[idx]
        price = (record_to_price(record, self.price_features) - self.price_mean) / self.price_std
        evidence = record_to_evidence(record, self.vocabs, self.top_k)
        evidence["numeric"] = (evidence["numeric"] - self.evidence_mean) / self.evidence_std
        events = record_to_events(record, self.vocabs, seq_len=price.shape[0])
        events["numeric"] = (events["numeric"] - self.event_mean) / self.event_std
        if self.event_text_dim > 0:
            text_embedding = self.event_text_embeddings.get(str(record.get("sample_id", "")))
            if text_embedding is None:
                text_embedding = np.zeros((price.shape[0], self.event_text_dim), dtype=np.float32)
            else:
                text_embedding = np.asarray(text_embedding, dtype=np.float32)
                if text_embedding.shape[0] != price.shape[0]:
                    aligned = np.zeros((price.shape[0], text_embedding.shape[-1]), dtype=np.float32)
                    keep = min(price.shape[0], text_embedding.shape[0])
                    aligned[-keep:] = text_embedding[-keep:]
                    text_embedding = aligned
                if text_embedding.shape[-1] != self.event_text_dim:
                    raise ValueError(
                        f"event text embedding dim mismatch for {record.get('sample_id')}: "
                        f"{text_embedding.shape[-1]} != {self.event_text_dim}"
                    )
            events["text_embedding"] = text_embedding
        if self.summary_text_dim > 0:
            summary_embedding = self.summary_text_embeddings.get(str(record.get("sample_id", "")))
            if summary_embedding is None:
                summary_embedding = np.zeros((self.summary_text_dim,), dtype=np.float32)
            else:
                summary_embedding = np.asarray(summary_embedding, dtype=np.float32)
                if summary_embedding.ndim != 1:
                    raise ValueError(
                        f"summary text embedding for {record.get('sample_id')} must be 1-D, got {summary_embedding.shape}"
                    )
                if summary_embedding.shape[-1] != self.summary_text_dim:
                    raise ValueError(
                        f"summary text embedding dim mismatch for {record.get('sample_id')}: "
                        f"{summary_embedding.shape[-1]} != {self.summary_text_dim}"
                    )
            events["summary_text_embedding"] = summary_embedding
        if self.event_context_dim > 0:
            event_context = self.event_context_features.get(str(record.get("sample_id", "")))
            if event_context is None:
                event_context = np.zeros((self.event_context_dim,), dtype=np.float32)
            else:
                event_context = np.asarray(event_context, dtype=np.float32)
                if event_context.ndim != 1:
                    raise ValueError(
                        f"event-context feature for {record.get('sample_id')} must be 1-D, got {event_context.shape}"
                    )
                if event_context.shape[-1] != self.event_context_dim:
                    raise ValueError(
                        f"event-context dim mismatch for {record.get('sample_id')}: "
                        f"{event_context.shape[-1]} != {self.event_context_dim}"
                    )
                event_context = (event_context - self.event_context_mean) / self.event_context_std
            events["event_context"] = event_context
        evidence_t = {
            key: torch.from_numpy(value) if isinstance(value, np.ndarray) else torch.tensor(value)
            for key, value in evidence.items()
        }
        events_t = {
            key: torch.from_numpy(value) if isinstance(value, np.ndarray) else torch.tensor(value)
            for key, value in events.items()
        }
        return torch.from_numpy(price).float(), evidence_t, events_t, torch.tensor(int(record["label_id"]), dtype=torch.long)


class MyStructuredModel(nn.Module):
    def __init__(self, args, top_k: int, num_price_features: int, num_classes: int | None = None):
        super().__init__()
        self.evidence_mode = args.evidence_mode
        self.timeseries_tokenizer = getattr(args, "timeseries_tokenizer", None) or getattr(args, "patch_encoder", "daily")
        if self.timeseries_tokenizer not in {"daily", "patch", "phase"}:
            raise ValueError(f"Unsupported time-series tokenizer: {self.timeseries_tokenizer!r}")
        self.patch_encoder = self.timeseries_tokenizer  # Deprecated compatibility alias.
        self.seq_len = int(getattr(args, "seq_len", 20) or 20)
        self.patch_len = max(1, min(self.seq_len, int(getattr(args, "patch_len", 16) or 16)))
        self.patch_stride = max(1, int(getattr(args, "patch_stride", 8) or 8))
        self.phase_period = max(1, min(self.seq_len, int(args.phase_period)))
        self.frequency_mode = args.frequency_mode if args.frequency_mode == "append" else "none"
        self.fusion_mode = (
            args.fusion_mode
            if args.fusion_mode in {"gated_append", "sigmoid_gated_append", "token_transformer", "branch_average", "branch_residual"}
            else "append"
        )
        self.multi_timeseries_tokenizers = tuple(
            part.strip()
            for part in str(getattr(args, "multi_timeseries_tokenizers", "") or "").split(",")
            if part.strip()
        )
        invalid_multi_tokenizers = [name for name in self.multi_timeseries_tokenizers if name not in {"daily", "patch"}]
        if invalid_multi_tokenizers:
            raise ValueError(f"Unsupported multi time-series tokenizer(s): {invalid_multi_tokenizers}")
        if self.multi_timeseries_tokenizers and self.fusion_mode not in {"token_transformer", "branch_average", "branch_residual"}:
            raise ValueError("--multi_timeseries_tokenizers requires token_transformer, branch_average, or branch_residual fusion.")
        self.gate_context = args.gate_context if self.fusion_mode in {"gated_append", "sigmoid_gated_append"} else "self"
        self.gate_floor = max(0.0, min(0.95, float(getattr(args, "gate_floor", 0.0) or 0.0)))
        self.event_mode = args.event_mode if args.event_mode == "timeline" else "none"
        self.event_text_embedding_dim = int(getattr(args, "event_text_embedding_dim", 0) or 0)
        self.summary_text_mode = args.summary_text_mode if args.summary_text_mode == "append" else "none"
        self.summary_text_embedding_dim = int(getattr(args, "summary_text_embedding_dim", 0) or 0)
        self.event_context_mode = args.event_context_mode if getattr(args, "event_context_mode", "none") == "append" else "none"
        self.event_context_dim = int(getattr(args, "event_context_dim", 0) or 0)
        self.num_classes = int(num_classes or getattr(args, "num_classes", len(LABEL_NAMES)))
        self.num_price_features = num_price_features
        self.frequency_bins = self.seq_len // 2 + 1
        self.frequency_input_dim = self.frequency_bins * self.num_price_features
        self.price_projection = nn.Linear(self.num_price_features, args.d_model)
        self.patch_projection = nn.Linear(self.patch_len * self.num_price_features, args.d_model)
        self.patch_token_count = int(math.floor((self.seq_len + self.patch_stride - self.patch_len) / self.patch_stride) + 1)
        self.phase_padded_len = int(math.ceil(self.seq_len / self.phase_period) * self.phase_period)
        self.phase_cycles = self.phase_padded_len // self.phase_period
        self.phase_projection = nn.Linear(self.phase_cycles * self.num_price_features, args.d_model)
        self.phase_embedding = nn.Embedding(self.phase_period, args.d_model)
        self.position = nn.Parameter(torch.zeros(1, max(64, self.seq_len, self.patch_token_count), args.d_model))
        price_layer = nn.TransformerEncoderLayer(
            d_model=args.d_model,
            nhead=args.n_heads,
            dim_feedforward=args.d_model * 4,
            dropout=args.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.price_encoder = nn.TransformerEncoder(price_layer, num_layers=args.layers)
        self.frequency_projection = None
        if self.frequency_mode != "none":
            self.frequency_projection = nn.Sequential(
                nn.LayerNorm(self.frequency_input_dim),
                nn.Linear(self.frequency_input_dim, args.d_model),
                nn.GELU(),
                nn.Dropout(args.dropout),
                nn.Linear(args.d_model, args.d_model),
            )

        self.feature_embedding = nn.Embedding(len(EVIDENCE_FEATURES), args.d_model)
        self.level_embedding = nn.Embedding(len(LEVELS), args.d_model)
        self.trend_embedding = nn.Embedding(len(TRENDS), args.d_model)
        self.support_embedding = nn.Embedding(len(SUPPORTS), args.d_model)
        self.strength_embedding = nn.Embedding(len(STRENGTHS), args.d_model)
        self.rank_embedding = nn.Embedding(top_k, args.d_model)
        self.uncertainty_embedding = nn.Embedding(len(UNCERTAINTIES), args.d_model)
        self.numeric_projection = nn.Sequential(
            nn.Linear(1, args.d_model),
            nn.GELU(),
            nn.Linear(args.d_model, args.d_model),
        )
        self.event_type_embedding = nn.Embedding(len(EVENT_TYPES), args.d_model)
        self.event_direction_embedding = nn.Embedding(len(DIRECTION_HINTS), args.d_model)
        self.event_polarity_embedding = nn.Embedding(len(POLARITIES), args.d_model)
        self.event_horizon_embedding = nn.Embedding(len(HORIZONS), args.d_model)
        self.event_specificity_embedding = nn.Embedding(len(TICKER_SPECIFICITIES), args.d_model)
        self.event_relevance_embedding = nn.Embedding(len(RELEVANCE_LEVELS), args.d_model)
        self.event_confidence_embedding = nn.Embedding(len(CONFIDENCE_LEVELS), args.d_model)
        self.event_source_embedding = nn.Embedding(len(EVIDENCE_SOURCES), args.d_model)
        self.event_numeric_projection = nn.Sequential(
            nn.Linear(1, args.d_model),
            nn.GELU(),
            nn.Linear(args.d_model, args.d_model),
        )
        self.event_text_projection = None
        if self.event_text_embedding_dim > 0:
            self.event_text_projection = nn.Sequential(
                nn.LayerNorm(self.event_text_embedding_dim),
                nn.Linear(self.event_text_embedding_dim, args.d_model),
                nn.GELU(),
                nn.Dropout(args.dropout),
                nn.Linear(args.d_model, args.d_model),
            )
        self.summary_text_projection = None
        if self.summary_text_mode != "none":
            self.summary_text_projection = nn.Sequential(
                nn.LayerNorm(self.summary_text_embedding_dim),
                nn.Linear(self.summary_text_embedding_dim, args.d_model),
                nn.GELU(),
                nn.Dropout(args.dropout),
                nn.Linear(args.d_model, args.d_model),
            )
        self.event_context_projection = None
        if self.event_context_mode != "none":
            self.event_context_projection = nn.Sequential(
                nn.LayerNorm(self.event_context_dim),
                nn.Linear(self.event_context_dim, args.d_model),
                nn.GELU(),
                nn.Dropout(args.dropout),
                nn.Linear(args.d_model, args.d_model),
            )
        self.modality_token_labels = (
            "cls",
            "time_series",
            "time_series_daily",
            "time_series_patch",
            "evidence",
            "time_series_evidence",
            "frequency",
            "event",
            "summary_text",
            "event_context",
        )
        self.modality_token_index = {label: idx for idx, label in enumerate(self.modality_token_labels)}
        self.cls_token = None
        self.modality_type_embedding = None
        self.modality_token_encoder = None
        self.modality_token_norm = None
        if self.fusion_mode == "token_transformer":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, args.d_model))
            self.modality_type_embedding = nn.Embedding(len(self.modality_token_labels), args.d_model)
            modality_layer = nn.TransformerEncoderLayer(
                d_model=args.d_model,
                nhead=args.n_heads,
                dim_feedforward=args.d_model * 4,
                dropout=args.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.modality_token_encoder = nn.TransformerEncoder(modality_layer, num_layers=max(1, args.layers))
            self.modality_token_norm = nn.LayerNorm(args.d_model)
            nn.init.normal_(self.cls_token, std=0.02)
        self.modality_gate = None
        if self.fusion_mode in {"gated_append", "sigmoid_gated_append"}:
            gate_hidden = max(8, args.d_model // 2)
            gate_input_dim = args.d_model if self.gate_context == "self" else args.d_model * 3
            self.modality_gate = nn.Sequential(
                nn.LayerNorm(gate_input_dim),
                nn.Linear(gate_input_dim, gate_hidden),
                nn.GELU(),
                nn.Dropout(args.dropout),
                nn.Linear(gate_hidden, 1),
            )
            nn.init.constant_(self.modality_gate[-1].bias, float(getattr(args, "gate_init_bias", 0.0) or 0.0))
        self.branch_aux_lambda = max(0.0, float(getattr(args, "branch_aux_lambda", 0.0) or 0.0))
        self.branch_diversity_lambda = max(0.0, float(getattr(args, "branch_diversity_lambda", 0.0) or 0.0))
        self.branch_alpha_mode = getattr(args, "branch_alpha_mode", "learned")
        self.branch_residual_scale = max(0.0, float(getattr(args, "branch_residual_scale", 1.0) or 0.0))
        self.branch_null_reference = getattr(args, "branch_null_reference", False)
        self.branch_anchor_label = "time_series_patch"
        self.branch_labels = tuple(label for label in self.modality_token_labels if label != "cls")
        self.branch_heads = None
        self.branch_residual_heads = None
        self.branch_alpha = None
        if self.fusion_mode in {"branch_average", "branch_residual"}:
            self.branch_heads = nn.ModuleDict(
                {label: nn.Linear(args.d_model, self.num_classes) for label in self.branch_labels}
            )
        if self.fusion_mode == "branch_residual":
            self.branch_residual_heads = nn.ModuleDict(
                {
                    label: nn.Sequential(
                        nn.LayerNorm(args.d_model * 3),
                        nn.Linear(args.d_model * 3, args.d_model),
                        nn.GELU(),
                        nn.Dropout(args.dropout),
                        nn.Linear(args.d_model, self.num_classes),
                    )
                    for label in self.branch_labels
                    if label != self.branch_anchor_label
                }
            )
            alpha_shape = (len(self.branch_labels), self.num_classes)
            if args.branch_alpha_mode == "learned":
                initial_alpha = 1.0
                inverse_softplus = math.log(math.expm1(initial_alpha))
                self.branch_alpha = nn.Parameter(torch.full(alpha_shape, inverse_softplus))
            else:
                del self.branch_alpha
                self.register_buffer("branch_alpha", torch.ones(alpha_shape))
        self.event_day_embedding = nn.Embedding(self.seq_len, args.d_model)
        self.event_norm = nn.LayerNorm(args.d_model)
        evidence_layer = nn.TransformerEncoderLayer(
            d_model=args.d_model,
            nhead=args.n_heads,
            dim_feedforward=args.d_model * 4,
            dropout=args.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.evidence_encoder = nn.TransformerEncoder(evidence_layer, num_layers=args.layers)
        self.evidence_score = nn.Sequential(
            nn.LayerNorm(args.d_model),
            nn.Linear(args.d_model, args.d_model),
            nn.GELU(),
            nn.Linear(args.d_model, 1),
        )
        fused_dim = args.d_model if args.evidence_mode == "none" else args.d_model * 3
        if self.frequency_mode != "none":
            fused_dim += args.d_model
        if self.event_mode != "none":
            fused_dim += args.d_model
        if self.summary_text_mode != "none":
            fused_dim += args.d_model
        if self.event_context_mode != "none":
            fused_dim += args.d_model
        if self.fusion_mode == "token_transformer":
            fused_dim = args.d_model
        self.head = None if self.fusion_mode in {"branch_average", "branch_residual"} else nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, args.d_model),
            nn.GELU(),
            nn.Dropout(args.dropout),
            nn.Linear(args.d_model, self.num_classes),
        )

    def encode_timeline_event_tokens(self, events: dict[str, torch.Tensor]) -> torch.Tensor:
        item = (
            self.event_type_embedding(events["event_type"].long())
            + self.event_direction_embedding(events["direction"].long())
            + self.event_polarity_embedding(events["polarity"].long())
            + self.event_horizon_embedding(events["horizon"].long())
            + self.event_specificity_embedding(events["specificity"].long())
            + self.event_relevance_embedding(events["relevance"].long())
            + self.event_confidence_embedding(events["confidence"].long())
            + self.event_source_embedding(events["source"].long())
            + self.event_numeric_projection(events["numeric"].float())
        )
        if self.event_text_projection is not None and "text_embedding" in events:
            item = item + self.event_text_projection(events["text_embedding"].float())
        mask = events["mask"].bool().unsqueeze(-1)
        return self.event_norm(item) * mask

    def encode_timeline_events(self, events: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = self.encode_timeline_event_tokens(events)
        mask = events["mask"].bool()
        seq_len = tokens.shape[1]
        day_ids = torch.arange(seq_len, device=tokens.device).clamp(max=self.seq_len - 1)
        day = self.event_day_embedding(day_ids).unsqueeze(0)
        tokens = tokens + day * mask.unsqueeze(-1)
        weights = mask.float().unsqueeze(-1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        return torch.sum(tokens * weights, dim=1) / denom

    def encode_event_branch(
        self,
        events: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.event_mode == "none" or events is None:
            return None, None
        if self.event_mode == "timeline":
            return self.encode_timeline_events(events), events["mask"].bool().any(dim=1)
        return None, None

    def encode_summary_text(self, events: dict[str, torch.Tensor] | None) -> torch.Tensor | None:
        if self.summary_text_projection is None or events is None or "summary_text_embedding" not in events:
            return None
        return self.summary_text_projection(events["summary_text_embedding"].float())

    def encode_event_context(self, events: dict[str, torch.Tensor] | None) -> torch.Tensor | None:
        if self.event_context_projection is None or events is None or "event_context" not in events:
            return None
        return self.event_context_projection(events["event_context"].float())

    def encode_frequency(self, x_price: torch.Tensor) -> torch.Tensor | None:
        if self.frequency_projection is None:
            return None
        centered = x_price.float() - x_price.float().mean(dim=1, keepdim=True)
        magnitude = torch.fft.rfft(centered, dim=1).abs()
        features = torch.log1p(magnitude).reshape(magnitude.shape[0], -1)
        return self.frequency_projection(features)

    def apply_modality_gate(
        self,
        parts: list[tuple[str, torch.Tensor]],
    ) -> tuple[list[torch.Tensor], dict[str, torch.Tensor | list[str]] | None]:
        if self.modality_gate is None:
            return [tensor for _, tensor in parts], None
        labels = [label for label, _ in parts]
        stacked = torch.stack([tensor for _, tensor in parts], dim=1)
        gate_input = stacked
        if self.gate_context == "global":
            context = stacked.mean(dim=1, keepdim=True).expand_as(stacked)
            gate_input = torch.cat([stacked, context, stacked * context], dim=-1)
        scores = self.modality_gate(gate_input).squeeze(-1)
        if self.fusion_mode == "sigmoid_gated_append":
            weights = torch.sigmoid(scores)
            if self.gate_floor > 0:
                weights = self.gate_floor + (1.0 - self.gate_floor) * weights
        else:
            weights = torch.softmax(scores, dim=1)
            if self.gate_floor > 0:
                num_modalities = weights.shape[1]
                floor = min(self.gate_floor, (1.0 / num_modalities) - 1e-6)
                weights = floor + (1.0 - floor * num_modalities) * weights
        gated = stacked * weights.unsqueeze(-1)
        return list(gated.unbind(dim=1)), {"labels": labels, "weights": weights}

    def price_token_targets(self, x_price: torch.Tensor, tokenizer: str | None = None) -> torch.Tensor:
        tokenizer = tokenizer or self.timeseries_tokenizer
        bsz, seq_len, _ = x_price.shape
        if tokenizer == "patch":
            x_input = x_price.float().permute(0, 2, 1)
            x_input = F.pad(x_input, (0, self.patch_stride), mode="replicate")
            patches = x_input.unfold(dimension=-1, size=self.patch_len, step=self.patch_stride)
            return patches.permute(0, 2, 3, 1).reshape(
                bsz,
                patches.shape[2],
                self.patch_len * self.num_price_features,
            )
        if tokenizer == "phase":
            pad = self.phase_padded_len - seq_len
            if pad > 0:
                x_input = F.pad(x_price, (0, 0, 0, pad))
            else:
                x_input = x_price
            return x_input.reshape(bsz, self.phase_cycles, self.phase_period, self.num_price_features).permute(
                0, 2, 1, 3
            ).reshape(bsz, self.phase_period, self.phase_cycles * self.num_price_features)
        return x_price

    def price_token_embeddings(self, x_price: torch.Tensor, tokenizer: str | None = None) -> torch.Tensor:
        tokenizer = tokenizer or self.timeseries_tokenizer
        targets = self.price_token_targets(x_price, tokenizer=tokenizer)
        if tokenizer == "patch":
            return self.patch_projection(targets) + self.position[:, : targets.shape[1], :]
        if tokenizer == "phase":
            phase_ids = torch.arange(self.phase_period, device=x_price.device)
            return self.phase_projection(targets) + self.phase_embedding(phase_ids).unsqueeze(0)
        return self.price_projection(targets) + self.position[:, : targets.shape[1], :]

    def encode_price(
        self,
        x_price: torch.Tensor,
        price_mask: torch.Tensor | None = None,
        return_tokens: bool = False,
        tokenizer: str | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        tokenizer = tokenizer or self.timeseries_tokenizer
        x = self.price_token_embeddings(x_price, tokenizer=tokenizer)
        if price_mask is not None:
            price_mask = price_mask.to(device=x.device, dtype=torch.bool)
            if price_mask.shape != x.shape[:2]:
                raise ValueError(f"price_mask shape {tuple(price_mask.shape)} != token shape {tuple(x.shape[:2])}")
            x = torch.where(price_mask.unsqueeze(-1), torch.zeros_like(x), x)
        price_token_count = x.shape[1]
        encoded = self.price_encoder(x)
        price_tokens = encoded[:, :price_token_count, :]
        if tokenizer in {"patch", "phase"}:
            price = encoded.mean(dim=1)
        else:
            price = encoded[:, -1, :]
        if return_tokens:
            return price, price_tokens
        return price

    def masked_price_token_reconstruction(
        self,
        x_price: torch.Tensor,
        price_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        target = self.price_token_embeddings(x_price).detach()
        _price, prediction = self.encode_price(x_price, price_mask=price_mask, return_tokens=True)
        price_mask = price_mask.to(device=prediction.device, dtype=torch.bool)
        if not bool(price_mask.any()):
            price_mask = torch.ones(price_mask.shape, device=prediction.device, dtype=torch.bool)
        pred_masked = F.normalize(prediction[price_mask], dim=-1)
        target_masked = F.normalize(target[price_mask], dim=-1)
        loss = F.mse_loss(pred_masked, target_masked)
        return {
            "prediction": prediction,
            "target": target,
            "mask": price_mask,
            "loss": loss,
        }

    def encode_evidence(self, evidence: dict[str, torch.Tensor]) -> torch.Tensor:
        feature = evidence["feature"].long()
        rank = torch.arange(feature.shape[1], device=feature.device).unsqueeze(0).expand_as(feature)
        item = (
            self.feature_embedding(feature)
            + self.level_embedding(evidence["level"].long())
            + self.trend_embedding(evidence["trend"].long())
            + self.support_embedding(evidence["support"].long())
            + self.strength_embedding(evidence["strength"].long())
            + self.rank_embedding(rank)
            + self.numeric_projection(evidence["numeric"].float())
        )
        mask = evidence["mask"].bool()
        encoded = self.evidence_encoder(item, src_key_padding_mask=~mask)
        scores = self.evidence_score(encoded).squeeze(-1).masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = torch.sum(encoded * weights, dim=1)
        return pooled + self.uncertainty_embedding(evidence["uncertainty"].long())

    def encode_modality_parts(
        self,
        x_price: torch.Tensor,
        evidence: dict[str, torch.Tensor],
        events: dict[str, torch.Tensor] | None = None,
        price_mask: torch.Tensor | None = None,
    ) -> list[tuple[str, torch.Tensor]]:
        if self.multi_timeseries_tokenizers:
            price_parts = []
            for tokenizer in self.multi_timeseries_tokenizers:
                branch_mask = price_mask if tokenizer == self.timeseries_tokenizer else None
                price_parts.append(
                    (
                        f"time_series_{tokenizer}",
                        self.encode_price(x_price, price_mask=branch_mask, tokenizer=tokenizer),
                    )
                )
            price = torch.stack([tensor for _, tensor in price_parts], dim=1).mean(dim=1)
        else:
            price = self.encode_price(x_price, price_mask=price_mask)
            price_parts = [("time_series", price)]
        frequency_vec = self.encode_frequency(x_price)
        evidence_vec = None
        if self.evidence_mode != "none":
            evidence_vec = self.encode_evidence(evidence)
        event_vec, _event_mask = self.encode_event_branch(events)
        if self.evidence_mode == "none":
            parts = list(price_parts)
        else:
            parts = [*price_parts, ("evidence", evidence_vec), ("time_series_evidence", price * evidence_vec)]
        if frequency_vec is not None:
            parts.append(("frequency", frequency_vec))
        if event_vec is not None:
            parts.append(("event", event_vec))
        summary_vec = self.encode_summary_text(events)
        if summary_vec is not None:
            parts.append(("summary_text", summary_vec))
        event_context_vec = self.encode_event_context(events)
        if event_context_vec is not None:
            parts.append(("event_context", event_context_vec))
        return parts

    def apply_modality_token_transformer(
        self,
        parts: list[tuple[str, torch.Tensor]],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | list[str] | int]]:
        if (
            self.cls_token is None
            or self.modality_type_embedding is None
            or self.modality_token_encoder is None
            or self.modality_token_norm is None
        ):
            raise RuntimeError("token_transformer fusion is not enabled for this model.")
        labels = [label for label, _ in parts]
        unknown = [label for label in labels if label not in self.modality_token_index]
        if unknown:
            raise ValueError(f"Unknown modality token labels: {unknown}")
        stacked = torch.stack([tensor for _, tensor in parts], dim=1)
        type_ids = torch.tensor(
            [self.modality_token_index[label] for label in labels],
            device=stacked.device,
            dtype=torch.long,
        )
        tokens = stacked + self.modality_type_embedding(type_ids).unsqueeze(0)
        cls_id = torch.tensor([self.modality_token_index["cls"]], device=stacked.device, dtype=torch.long)
        cls = self.cls_token.expand(stacked.shape[0], -1, -1) + self.modality_type_embedding(cls_id).unsqueeze(0)
        encoded = self.modality_token_encoder(torch.cat([cls, tokens], dim=1))
        pooled = self.modality_token_norm(encoded[:, 0, :])
        return pooled, {"labels": labels, "weights": None, "token_count": int(stacked.shape[1])}

    def apply_branch_residual_fusion(
        self,
        parts: list[tuple[str, torch.Tensor]],
    ) -> tuple[torch.Tensor, dict[str, object]]:
        if self.branch_heads is None or self.branch_residual_heads is None or self.branch_alpha is None:
            raise RuntimeError("branch_residual fusion is not enabled for this model.")
        part_map = dict(parts)
        anchor = part_map.get(self.branch_anchor_label)
        if anchor is None:
            raise ValueError(
                f"branch_residual fusion requires {self.branch_anchor_label!r}; active labels are {list(part_map)}"
            )
        branch_logits = {label: self.branch_heads[label](value) for label, value in parts}
        final_logits = branch_logits[self.branch_anchor_label]
        residuals = {}
        alpha = self.branch_alpha if self.branch_alpha_mode == "fixed" else F.softplus(self.branch_alpha)
        alpha_by_label = {label: alpha[index] for index, label in enumerate(self.branch_labels)}
        for label, value in parts:
            if label == self.branch_anchor_label:
                continue
            interaction = torch.cat([anchor, value, anchor * value], dim=-1)
            head = self.branch_residual_heads[label]
            if self.branch_null_reference:
                zeros = torch.zeros_like(value)
                reference = torch.cat([anchor, zeros, zeros], dim=-1)
                norm, projection, activation, dropout, output = head
                hidden = activation(projection(norm(interaction))) - activation(projection(norm(reference)))
                residual = F.linear(dropout(hidden), output.weight)
            else:
                residual = head(interaction)
            final_logits = final_logits + self.branch_residual_scale * alpha_by_label[label].unsqueeze(0) * residual
            residuals[label] = residual
        return final_logits, {
            "labels": [label for label, _ in parts],
            "branch_logits": branch_logits,
            "residuals": residuals,
            "alpha": alpha_by_label,
            "residual_scale": self.branch_residual_scale,
        }

    def apply_branch_average_fusion(
        self,
        parts: list[tuple[str, torch.Tensor]],
    ) -> tuple[torch.Tensor, dict[str, object]]:
        if self.branch_heads is None:
            raise RuntimeError("branch_average fusion is not enabled for this model.")
        branch_logits = {label: self.branch_heads[label](value) for label, value in parts}
        logits = torch.stack(list(branch_logits.values()), dim=1).mean(dim=1)
        return logits, {"labels": [label for label, _ in parts], "branch_logits": branch_logits}

    def encode_sample(
        self,
        x_price: torch.Tensor,
        evidence: dict[str, torch.Tensor],
        events: dict[str, torch.Tensor] | None = None,
        price_mask: torch.Tensor | None = None,
        return_reconstruction: bool = False,
        return_gate_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        parts = self.encode_modality_parts(x_price, evidence, events=events, price_mask=price_mask)
        if self.fusion_mode == "token_transformer":
            emb, token_info = self.apply_modality_token_transformer(parts)
            if return_reconstruction:
                recon = (
                    self.masked_price_token_reconstruction(x_price, price_mask)
                    if price_mask is not None
                    else None
                )
                if return_gate_weights:
                    return emb, token_info, recon
                return emb, recon
            if return_gate_weights:
                return emb, token_info
            return emb
        gated_parts, gate_info = self.apply_modality_gate(parts)
        emb = torch.cat(gated_parts, dim=-1)
        if return_reconstruction:
            recon = (
                self.masked_price_token_reconstruction(x_price, price_mask)
                if price_mask is not None
                else None
            )
            if return_gate_weights:
                return emb, gate_info or {"labels": [label for label, _ in parts], "weights": None}, recon
            return emb, recon
        if return_gate_weights:
            return emb, gate_info or {"labels": [label for label, _ in parts], "weights": None}
        return emb

    def classify_embedding(self, emb: torch.Tensor, use_retrieval: bool = True) -> torch.Tensor:
        del use_retrieval  # Kept for callers that still pass the legacy argument.
        if self.head is None:
            raise RuntimeError(f"{self.fusion_mode} fusion returns logits directly and has no embedding head.")
        return self.head(emb)

    def forward(
        self,
        x_price: torch.Tensor,
        evidence: dict[str, torch.Tensor],
        events: dict[str, torch.Tensor] | None = None,
        return_embedding: bool = False,
        return_reconstruction: bool = False,
        price_mask: torch.Tensor | None = None,
        use_retrieval: bool = True,
        return_gate_weights: bool = False,
        return_branch_info: bool = False,
    ):
        if self.fusion_mode in {"branch_average", "branch_residual"}:
            parts = self.encode_modality_parts(x_price, evidence, events=events, price_mask=price_mask)
            if self.fusion_mode == "branch_average":
                logits, branch_info = self.apply_branch_average_fusion(parts)
            else:
                logits, branch_info = self.apply_branch_residual_fusion(parts)
            if return_branch_info:
                return logits, branch_info
            return logits
        encoded = self.encode_sample(
            x_price,
            evidence,
            events=events,
            price_mask=price_mask,
            return_reconstruction=return_reconstruction,
            return_gate_weights=return_gate_weights,
        )
        reconstruction = None
        if return_reconstruction and return_gate_weights:
            emb, gate_info, reconstruction = encoded
        elif return_reconstruction:
            emb, reconstruction = encoded
            gate_info = None
        elif return_gate_weights:
            emb, gate_info = encoded
        else:
            emb = encoded
            gate_info = None
        logits = self.classify_embedding(emb, use_retrieval=use_retrieval)
        if return_reconstruction and return_embedding and return_gate_weights:
            return logits, emb, gate_info, reconstruction
        if return_reconstruction and return_embedding:
            return logits, emb, reconstruction
        if return_reconstruction and return_gate_weights:
            return logits, gate_info, reconstruction
        if return_reconstruction:
            return logits, reconstruction
        if return_embedding and return_gate_weights:
            return logits, emb, gate_info
        if return_gate_weights:
            return logits, gate_info
        if return_embedding:
            return logits, emb
        return logits


def collate_to_device(batch, device: torch.device):
    x_price, evidence, events, labels = batch
    x_price = x_price.float().to(device)
    evidence = {key: value.to(device) for key, value in evidence.items()}
    events = {key: value.to(device) for key, value in events.items()}
    labels = labels.long().to(device)
    return x_price, evidence, events, labels


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, loss: float | None = None) -> dict:
    metrics = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro")),
        "auroc": float("nan"),
    }
    if loss is not None:
        metrics["loss"] = float(loss)
    try:
        if y_prob.ndim == 2 and y_prob.shape[1] == 2:
            metrics["auroc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            metrics["auroc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except ValueError:
        metrics["auroc"] = float("nan")
    return metrics


def evaluate(model, loader, criterion, device: torch.device, max_batches: int | None = None) -> dict:
    model.eval()
    losses, trues, preds, probs = [], [], [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x_price, evidence, events, labels = collate_to_device(batch, device)
            logits = model(x_price, evidence, events)
            loss = criterion(logits, labels)
            prob = F.softmax(logits, dim=-1)
            losses.append(float(loss.item()))
            trues.append(labels.detach().cpu())
            preds.append(torch.argmax(prob, dim=-1).detach().cpu())
            probs.append(prob.detach().cpu())
    if not trues:
        return {"n": 0, "accuracy": 0.0, "f1_macro": 0.0, "f1_micro": 0.0, "auroc": float("nan"), "loss": math.nan}
    return classification_metrics(
        torch.cat(trues).numpy(),
        torch.cat(preds).numpy(),
        torch.cat(probs).numpy(),
        float(np.mean(losses)) if losses else math.nan,
    )


def collect_outputs(model, loader, device: torch.device, max_batches: int | None = None) -> dict[str, np.ndarray]:
    model.eval()
    trues, preds, probs = [], [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x_price, evidence, events, labels = collate_to_device(batch, device)
            prob = F.softmax(model(x_price, evidence, events), dim=-1)
            trues.append(labels.detach().cpu())
            preds.append(torch.argmax(prob, dim=-1).detach().cpu())
            probs.append(prob.detach().cpu())
    if not trues:
        return {
            "y_true": np.asarray([], dtype=np.int64),
            "encoder_pred": np.asarray([], dtype=np.int64),
            "encoder_probs": np.zeros((0, 0), dtype=np.float32),
        }
    return {
        "y_true": torch.cat(trues).numpy().astype(np.int64),
        "encoder_pred": torch.cat(preds).numpy().astype(np.int64),
        "encoder_probs": torch.cat(probs).numpy().astype(np.float32),
    }


def export_strict_encoder_bank(
    bank_root: str | None,
    dataset_name: str,
    datasets: dict[str, FNSPIDStructuredDataset],
    loaders: dict[str, DataLoader],
    model,
    device: torch.device,
    strict_protocol_info: dict,
    class_names: tuple[str, ...] | list[str],
    args,
    run_dir: Path,
) -> dict | None:
    if not bank_root:
        return None
    if strict_protocol_info.get("enabled") is not True:
        raise ValueError("--strict_bank_root requires --strict_manifest.")
    if strict_protocol_info.get("protocol") != "ttca_original_split_single_val_v1":
        raise ValueError("--strict_bank_root currently supports ttca_original_split_single_val_v1.")
    root = Path(bank_root).resolve()
    dataset_dir = root / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    val_outputs = collect_outputs(model, loaders["val"], device)
    final_outputs = collect_outputs(model, loaders["test"], device)
    val_ids = np.asarray([str(row["sample_id"]) for row in datasets["val"].records])
    final_ids = np.asarray([str(row["sample_id"]) for row in datasets["test"].records])
    if len(val_ids) != int(val_outputs["encoder_probs"].shape[0]):
        raise RuntimeError(f"{dataset_name} val output length mismatch during strict bank export.")
    if len(final_ids) != int(final_outputs["encoder_probs"].shape[0]):
        raise RuntimeError(f"{dataset_name} final_test output length mismatch during strict bank export.")

    np.savez(
        dataset_dir / "val.npz",
        sample_ids=val_ids,
        encoder_pred=val_outputs["encoder_pred"],
        encoder_probs=val_outputs["encoder_probs"],
        y_true=val_outputs["y_true"],
    )
    np.savez(
        dataset_dir / "final_test.npz",
        sample_ids=final_ids,
        encoder_pred=final_outputs["encoder_pred"],
        encoder_probs=final_outputs["encoder_probs"],
    )
    metadata = {
        "method": "structured_evidence_only_strict_encoder_bank",
        "source_run_dir": str(run_dir),
        "dataset": dataset_name,
        "seed": int(args.seed),
        "class_names": list(class_names),
        "strict_protocol": strict_protocol_info,
        "files": {
            "val": "val.npz",
            "final_test": "final_test.npz",
        },
        "sizes": {
            "val": int(len(val_ids)),
            "final_test": int(len(final_ids)),
        },
        "model": {
            "d_model": args.d_model,
            "num_classes": len(class_names),
            "seq_len": args.seq_len,
            "price_features": list(parse_price_features(args.price_features, valid_features=timecap_dataset_metadata(dataset_name)["price_features"])),
            "n_heads": args.n_heads,
            "layers": args.layers,
            "dropout": args.dropout,
            "timeseries_tokenizer": args.timeseries_tokenizer,
            "multi_timeseries_tokenizers": args.multi_timeseries_tokenizers,
            "patch_len": args.patch_len,
            "patch_stride": args.patch_stride,
            "phase_period": args.phase_period,
            "frequency_mode": args.frequency_mode,
            "fusion_mode": args.fusion_mode,
            "event_mode": args.event_mode,
            "summary_text_mode": args.summary_text_mode,
            "summary_text_embedding_dim": args.summary_text_embedding_dim,
            "event_context_mode": args.event_context_mode,
            "event_context_dim": args.event_context_dim,
            "gate_context": args.gate_context,
            "gate_floor": args.gate_floor,
            "gate_init_bias": args.gate_init_bias,
            "branch_aux_lambda": args.branch_aux_lambda,
            "branch_diversity_lambda": args.branch_diversity_lambda,
            "branch_alpha_mode": args.branch_alpha_mode,
            "branch_residual_scale": args.branch_residual_scale,
            "branch_null_reference": args.branch_null_reference,
        },
        "optimization": {
            "epochs_requested": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "loss_type": args.loss_type,
        },
        "label_policy": {
            "val_contains_y_true": True,
            "final_test_contains_y_true": False,
        },
    }
    write_json(dataset_dir / "metadata.json", metadata)
    return {
        "root": str(root),
        "dataset_dir": str(dataset_dir),
        "val_npz": str(dataset_dir / "val.npz"),
        "final_test_npz": str(dataset_dir / "final_test.npz"),
        "metadata": str(dataset_dir / "metadata.json"),
        "sizes": metadata["sizes"],
        "label_policy": metadata["label_policy"],
    }


def collect_gate_stats(model, loader, device: torch.device, max_batches: int | None = None) -> dict | None:
    if getattr(model, "modality_gate", None) is None:
        return None
    model.eval()
    labels = None
    total = 0
    sums = None
    active_sums = None
    sq_sums = None
    entropy_sum = 0.0
    weight_sum_total = 0.0
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x_price, evidence, events, _labels = collate_to_device(batch, device)
            _logits, gate_info = model(x_price, evidence, events, return_gate_weights=True)
            if not gate_info or gate_info.get("weights") is None:
                continue
            weights = gate_info["weights"].detach().cpu()
            if labels is None:
                labels = list(gate_info["labels"])
                sums = torch.zeros(weights.shape[1], dtype=torch.float64)
                active_sums = torch.zeros(weights.shape[1], dtype=torch.float64)
                sq_sums = torch.zeros(weights.shape[1], dtype=torch.float64)
            sums += weights.double().sum(dim=0)
            sq_sums += weights.double().square().sum(dim=0)
            active_sums += (weights > 0.5).double().sum(dim=0)
            clamped = weights.double().clamp(1e-8, 1.0 - 1e-8)
            if getattr(model, "fusion_mode", None) == "sigmoid_gated_append":
                entropy = -(clamped * torch.log(clamped) + (1.0 - clamped) * torch.log(1.0 - clamped)).mean(dim=1)
                entropy = entropy / math.log(2.0)
            else:
                entropy = -(clamped * torch.log(clamped)).sum(dim=1) / math.log(max(2, weights.shape[1]))
            entropy_sum += float(entropy.sum().item())
            weight_sum_total += float(weights.double().sum(dim=1).sum().item())
            total += int(weights.shape[0])
    if labels is None or sums is None or active_sums is None or sq_sums is None or total == 0:
        return None
    means = (sums / total).tolist()
    variances = (sq_sums / total - (sums / total).square()).clamp_min(0.0)
    stds = torch.sqrt(variances).tolist()
    active = (active_sums / total).tolist()
    return {
        "n": total,
        "mean_weight": {label: float(value) for label, value in zip(labels, means)},
        "std_weight": {label: float(value) for label, value in zip(labels, stds)},
        "active_fraction_gt_0_5": {label: float(value) for label, value in zip(labels, active)},
        "mean_active_modalities_gt_0_5": float(sum(active)),
        "mean_gate_entropy": float(entropy_sum / total),
        "mean_gate_sum": float(weight_sum_total / total),
    }


def collect_branch_diagnostics(model, loader, device: torch.device, max_batches: int | None = None) -> dict | None:
    if getattr(model, "fusion_mode", None) not in {"branch_average", "branch_residual"}:
        return None
    model.eval()
    labels = []
    branch_logits: dict[str, list[torch.Tensor]] = {}
    residual_norms: dict[str, list[torch.Tensor]] = {}
    alpha_values = {}
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x_price, evidence, events, batch_labels = collate_to_device(batch, device)
            _logits, info = model(x_price, evidence, events, return_branch_info=True)
            labels.append(batch_labels.detach().cpu())
            for label, logits in info["branch_logits"].items():
                branch_logits.setdefault(label, []).append(logits.detach().cpu())
            for label, residual in info.get("residuals", {}).items():
                residual_norms.setdefault(label, []).append(residual.norm(dim=-1).detach().cpu())
            for label, alpha in info.get("alpha", {}).items():
                alpha_values[label] = alpha.detach().cpu().tolist()
    if not labels:
        return {"branch_metrics": {}, "residual_norm": {}, "alpha": alpha_values}
    y_true = torch.cat(labels).numpy()
    diagnostics = {}
    for label, logits_list in branch_logits.items():
        logits = torch.cat(logits_list)
        probs = F.softmax(logits, dim=-1).numpy()
        preds = np.argmax(probs, axis=-1)
        diagnostics[label] = classification_metrics(y_true, preds, probs)
    return {
        "branch_metrics": diagnostics,
        "residual_norm": {
            label: float(torch.cat(values).mean().item()) for label, values in residual_norms.items()
        },
        "alpha": alpha_values,
    }


def train_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device: torch.device,
    grad_clip: float,
    gate_sparsity_lambda: float = 0.0,
    max_batches: int | None = None,
) -> float:
    model.train()
    losses = []
    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x_price, evidence, events, labels = collate_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        if getattr(model, "fusion_mode", None) in {"branch_average", "branch_residual"}:
            logits, branch_info = model(x_price, evidence, events, return_branch_info=True)
            loss = criterion(logits, labels)
            branch_logits = branch_info["branch_logits"]
            if model.branch_aux_lambda > 0:
                branch_losses = [criterion(branch_logits[label], labels) for label in branch_info["labels"]]
                loss = loss + model.branch_aux_lambda * torch.stack(branch_losses).mean()
            if model.fusion_mode == "branch_residual" and model.branch_diversity_lambda > 0:
                residuals = list(branch_info["residuals"].values())
                if len(residuals) > 1 and labels.shape[0] > 1:
                    normalized = [F.normalize(residual - residual.mean(dim=0, keepdim=True), dim=-1) for residual in residuals]
                    diversity_terms = [
                        (left * right).sum(dim=-1).pow(2).mean()
                        for index, left in enumerate(normalized)
                        for right in normalized[index + 1 :]
                    ]
                    loss = loss + model.branch_diversity_lambda * torch.stack(diversity_terms).mean()
        elif gate_sparsity_lambda > 0 and getattr(model, "fusion_mode", None) == "sigmoid_gated_append":
            logits, gate_info = model(x_price, evidence, events, return_gate_weights=True)
            loss = criterion(logits, labels)
            if gate_info and gate_info.get("weights") is not None:
                loss = loss + gate_sparsity_lambda * gate_info["weights"].mean()
        else:
            loss = criterion(model(x_price, evidence, events), labels)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else math.nan


TimeCAPStructuredOnlyModel = MyStructuredModel
FNSPIDStructuredModel = MyStructuredModel


def refresh_retrieval_memory(model: MyStructuredModel, loader, device: torch.device) -> None:
    del model, loader, device
    return None


def load_initial_checkpoint(model: nn.Module, checkpoint_path: str | None) -> dict:
    if not checkpoint_path:
        return {"path": None, "loaded": 0, "skipped": 0}
    path = Path(checkpoint_path)
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    current = model.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and tuple(value.shape) == tuple(current[key].shape)
    }
    skipped = len(state) - len(compatible)
    model.load_state_dict(compatible, strict=False)
    return {"path": str(path), "loaded": len(compatible), "skipped": skipped}


def trainable_parameters(model: nn.Module):
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def load_event_text_embedding_bank(path: str | None) -> tuple[dict[str, np.ndarray], int, dict]:
    if not path:
        return {}, 0, {"path": None, "loaded": 0, "embedding_dim": 0}
    data = np.load(Path(path), allow_pickle=False)
    sample_ids = [str(value) for value in data["sample_ids"].tolist()]
    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    if embeddings.ndim != 3:
        raise ValueError(f"Expected embeddings with shape [sample, seq, dim], got {embeddings.shape}")
    if len(sample_ids) != embeddings.shape[0]:
        raise ValueError(f"sample_ids length {len(sample_ids)} != embedding rows {embeddings.shape[0]}")
    bank = {sample_id: embeddings[idx] for idx, sample_id in enumerate(sample_ids)}
    return bank, int(embeddings.shape[-1]), {
        "path": str(path),
        "loaded": len(bank),
        "shape": list(embeddings.shape),
        "embedding_dim": int(embeddings.shape[-1]),
    }


def load_summary_text_embedding_bank(
    path: str | None,
    allowed_sample_ids: set[str] | None = None,
) -> tuple[dict[str, np.ndarray], int, dict]:
    if not path:
        return {}, 0, {"path": None, "loaded": 0, "embedding_dim": 0}
    data = np.load(Path(path), allow_pickle=False)
    sample_ids = [str(value) for value in data["sample_ids"].tolist()]
    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    if embeddings.ndim != 2:
        raise ValueError(f"Expected summary embeddings with shape [sample, dim], got {embeddings.shape}")
    if len(sample_ids) != embeddings.shape[0]:
        raise ValueError(f"sample_ids length {len(sample_ids)} != embedding rows {embeddings.shape[0]}")
    bank = {
        sample_id: embeddings[idx]
        for idx, sample_id in enumerate(sample_ids)
        if allowed_sample_ids is None or sample_id in allowed_sample_ids
    }
    if allowed_sample_ids is not None:
        missing = allowed_sample_ids.difference(bank)
        if missing:
            raise RuntimeError(f"Summary embedding bank is missing allowed sample IDs: {sorted(missing)[:10]}")
    return bank, int(embeddings.shape[-1]), {
        "path": str(path),
        "loaded": len(bank),
        "archive_rows": len(sample_ids),
        "restricted_to_allowed_sample_ids": allowed_sample_ids is not None,
        "shape": list(embeddings.shape),
        "embedding_dim": int(embeddings.shape[-1]),
    }


def load_event_context_feature_bank(path: str | None) -> tuple[dict[str, np.ndarray], int, dict]:
    if not path:
        return {}, 0, {"path": None, "loaded": 0, "feature_dim": 0}
    data = np.load(Path(path), allow_pickle=True)
    required = {"sample_ids", "features"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"Event-context feature file is missing arrays: {sorted(missing)}")
    sample_ids = [str(value) for value in data["sample_ids"].tolist()]
    features = np.asarray(data["features"], dtype=np.float32)
    if features.ndim != 2:
        raise ValueError(f"Expected event-context features with shape [sample, dim], got {features.shape}")
    if len(sample_ids) != features.shape[0]:
        raise ValueError(f"sample_ids length {len(sample_ids)} != feature rows {features.shape[0]}")
    feature_names = [str(value) for value in data["feature_names"].tolist()] if "feature_names" in data.files else []
    bank = {sample_id: features[idx] for idx, sample_id in enumerate(sample_ids)}
    return bank, int(features.shape[-1]), {
        "path": str(path),
        "loaded": len(bank),
        "shape": list(features.shape),
        "feature_dim": int(features.shape[-1]),
        "feature_names": feature_names,
    }


def build_datasets(
    records: list[dict],
    top_k: int,
    price_features: tuple[str, ...],
    event_text_embeddings: dict[str, np.ndarray] | None = None,
    event_text_dim: int = 0,
    summary_text_embeddings: dict[str, np.ndarray] | None = None,
    summary_text_dim: int = 0,
    event_context_features: dict[str, np.ndarray] | None = None,
    event_context_dim: int = 0,
    class_names: tuple[str, ...] | list[str] = LABEL_NAMES,
):
    train_records = [row for row in records if row["split"] == "train"]
    if not train_records:
        raise RuntimeError("Need non-empty train split.")
    price_values = np.concatenate([record_to_price(row, price_features) for row in train_records], axis=0)
    price_mean, price_std = safe_stats(price_values)

    vocabs = build_vocabs()
    evidence_values = []
    event_values = []
    for row in train_records:
        ev = record_to_evidence(row, vocabs, top_k)
        evidence_values.append(ev["numeric"])
        events = record_to_events(row, vocabs)
        event_values.append(events["numeric"])
    evidence_mean, evidence_std = safe_stats(np.concatenate(evidence_values, axis=0))
    event_mean, event_std = safe_stats(np.concatenate(event_values, axis=0))
    event_context_mean = np.zeros((event_context_dim,), dtype=np.float32)
    event_context_std = np.ones((event_context_dim,), dtype=np.float32)
    if event_context_dim > 0:
        event_context_features = event_context_features or {}
        context_values = []
        for row in train_records:
            context = event_context_features.get(str(row.get("sample_id", "")))
            if context is not None:
                context_values.append(np.asarray(context, dtype=np.float32))
        if context_values:
            event_context_mean, event_context_std = safe_stats(np.stack(context_values, axis=0))

    return {
        split: FNSPIDStructuredDataset(
            records,
            split,
            price_mean,
            price_std,
            evidence_mean,
            evidence_std,
            event_mean,
            event_std,
            top_k,
            vocabs,
            price_features,
            event_text_embeddings,
            event_text_dim,
            summary_text_embeddings,
            summary_text_dim,
            event_context_features,
            event_context_dim,
            event_context_mean,
            event_context_std,
            class_names,
        )
        for split in ("train", "val", "test")
    }


def class_weight_tensor(train_data: FNSPIDStructuredDataset, device: torch.device) -> torch.Tensor:
    freq = np.asarray(train_data.class_freq, dtype=np.float32)
    freq = np.maximum(freq, 1.0)
    weights = freq.sum() / (len(freq) * freq)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_dir_for(args) -> Path:
    if args.run_name:
        return Path(args.output_root) / args.run_name
    if args.timecap_dataset != "none":
        return Path(args.output_root) / (
            f"{args.timecap_dataset}_timecap_structured_"
            f"ev{args.evidence_mode}_{args.fusion_mode}_seed{args.seed}_dm{args.d_model}_lr{args.learning_rate:g}"
        )
    return Path(args.output_root) / f"fnspid_se_{args.evidence_mode}_seed{args.seed}_dm{args.d_model}_lr{args.learning_rate:g}"


def main() -> None:
    run_started_at = time.time()
    args = parse_args()
    timecap_dataset = args.timecap_dataset != "none"
    if args.output_root is None:
        run_root_name = "runs_timecap_ttca" if timecap_dataset else "runs_fnspid_structured"
        args.output_root = str(REPO_ROOT / "experiments" / "time_series_multimodal_tta" / run_root_name)
    if args.development_only and not args.strict_manifest:
        raise ValueError("--development_only requires --strict_manifest.")
    if args.development_only and args.strict_bank_root:
        raise ValueError("--development_only forbids --strict_bank_root and final-test bank export.")
    if timecap_dataset and args.evidence_mode == "structured":
        print(
            json.dumps(
                {
                    "warning": "TimeCAP finance adapter has no external structured evidence; using evidence_mode=none.",
                    "requested_timecap_dataset": args.timecap_dataset,
                },
                ensure_ascii=True,
            )
        )
        args.evidence_mode = "none"
    if args.event_mode != "none" and args.evidence_mode != "none" and not args.allow_external_overlap:
        raise ValueError(
            "event features and structured evidence both derive from external/news evidence. "
            "Use --evidence_mode none for the strict event branch, or pass "
            "--allow_external_overlap only for a non-main ablation."
        )
    set_seed(args.seed)
    device = choose_device()
    if timecap_dataset:
        records, timecap_meta = load_timecap_records(args.timecap_dataset, args.timecap_data_root)
        dataset_name = args.timecap_dataset
        records, strict_protocol_info = apply_strict_manifest_splits(records, dataset_name, args.strict_manifest)
        if args.development_only:
            excluded_test_count = sum(1 for row in records if row["split"] == "test")
            records = [row for row in records if row["split"] != "test"]
            loaded_original_split_counts = Counter(str(row.get("original_split", "")) for row in records)
            strict_protocol_info = {
                **strict_protocol_info,
                "development_only": True,
                "loaded_record_count": len(records),
                "heldout_record_count": 0,
                "excluded_heldout_record_count": excluded_test_count,
                "strict_scope": "train_validation_only",
                "test_records_loaded": False,
                "split_mapping": {"train": "train", "val": "val", "final_test": "excluded"},
                "original_split_counts_in_loaded_rows": dict(loaded_original_split_counts),
            }
        data_source = {
            "type": timecap_meta["type"],
            "dataset": args.timecap_dataset,
            "data_root": str(Path(args.timecap_data_root)),
        }
        valid_price_features = timecap_meta["price_features"]
        class_names = timecap_meta["class_names"]
    else:
        records = list(read_jsonl(Path(args.input)))
        dataset_name = "fnspid_subset"
        strict_protocol_info = {"enabled": False}
        data_source = {
            "type": "fnspid_jsonl",
            "input": str(Path(args.input)),
        }
        valid_price_features = PRICE_FEATURES
        class_names = LABEL_NAMES
    if not records:
        raise RuntimeError(f"No records for {data_source}")

    price_features = parse_price_features(args.price_features, valid_features=valid_price_features)
    event_text_embeddings, event_text_dim, event_text_info = load_event_text_embedding_bank(args.event_text_embedding_path)
    if event_text_dim:
        args.event_text_embedding_dim = event_text_dim
    allowed_summary_ids = {str(row["sample_id"]) for row in records} if args.development_only else None
    summary_text_embeddings, summary_text_dim, summary_text_info = load_summary_text_embedding_bank(
        args.summary_text_embedding_path if args.summary_text_mode != "none" else None,
        allowed_sample_ids=allowed_summary_ids,
    )
    if summary_text_dim:
        args.summary_text_embedding_dim = summary_text_dim
    if args.summary_text_mode != "none" and args.summary_text_embedding_dim <= 0:
        raise ValueError("--summary_text_mode append requires --summary_text_embedding_path with non-empty embeddings.")
    event_context_features, event_context_dim, event_context_info = load_event_context_feature_bank(
        args.event_context_path if args.event_context_mode != "none" else None
    )
    if event_context_dim:
        args.event_context_dim = event_context_dim
    if args.event_context_mode != "none" and args.event_context_dim <= 0:
        raise ValueError("--event_context_mode append requires --event_context_path with non-empty features.")
    top_k = len(records[0]["evidence_state"]["evidence"])
    args.seq_len = len(records[0]["x_price"])
    datasets = build_datasets(
        records,
        top_k,
        price_features,
        event_text_embeddings=event_text_embeddings,
        event_text_dim=event_text_dim,
        summary_text_embeddings=summary_text_embeddings,
        summary_text_dim=summary_text_dim,
        event_context_features=event_context_features,
        event_context_dim=event_context_dim,
        class_names=class_names,
    )
    if not datasets["test"] and not args.development_only:
        raise RuntimeError("Need non-empty test split.")
    loaders = {
        split: DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            num_workers=args.num_workers,
            drop_last=False,
        )
        for split, ds in datasets.items()
    }

    args.num_classes = len(class_names)
    model = MyStructuredModel(
        args,
        top_k=top_k,
        num_price_features=len(price_features),
        num_classes=len(class_names),
    ).float().to(device)
    init_checkpoint_info = load_initial_checkpoint(model, args.init_checkpoint)
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    freeze_info = {"trainable_parameters": trainable_count, "frozen_parameters": 0}
    if args.loss_type == "weighted":
        criterion = nn.CrossEntropyLoss(weight=class_weight_tensor(datasets["train"], device))
    else:
        criterion = nn.CrossEntropyLoss()
    params = trainable_parameters(model)
    if not params:
        raise RuntimeError("No trainable parameters remain after freezing.")
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=args.weight_decay)
    refresh_retrieval_memory(model, loaders["train"], device)

    run_dir = run_dir_for(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_state = None
    best_epoch = 0
    best_score = -float("inf")
    stale = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model,
            loaders["train"],
            criterion,
            optimizer,
            device,
            args.grad_clip,
            args.gate_sparsity_lambda,
            args.max_train_batches,
        )
        refresh_retrieval_memory(model, loaders["train"], device)
        val_metrics = evaluate(model, loaders["val"], criterion, device, args.max_eval_batches) if len(datasets["val"]) else {"f1_macro": -train_loss}
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=True, allow_nan=True))
        score = val_metrics["f1_macro"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(best_state, run_dir / "best_model.pth")
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    refresh_retrieval_memory(model, loaders["train"], device)
    val_metrics = evaluate(model, loaders["val"], criterion, device, args.max_eval_batches) if len(datasets["val"]) else None
    branch_diagnostics = collect_branch_diagnostics(model, loaders["val"], device, args.max_eval_batches)
    strict_single_val = strict_protocol_info.get("protocol") == "ttca_original_split_single_val_v1"
    if args.development_only:
        test_metrics = None
        test_gate_stats = None
        test_metric_scope = "not_loaded_development_only"
    elif strict_single_val:
        test_metrics = None
        test_gate_stats = None
        test_metric_scope = "not_evaluated_final_test"
    else:
        test_metrics = evaluate(model, loaders["test"], criterion, device, args.max_eval_batches)
        test_gate_stats = collect_gate_stats(model, loaders["test"], device, args.max_eval_batches)
        test_metric_scope = "strict_dev" if strict_protocol_info.get("enabled") else "standard_test"
    strict_encoder_bank_info = export_strict_encoder_bank(
        args.strict_bank_root,
        dataset_name,
        datasets,
        loaders,
        model,
        device,
        strict_protocol_info,
        class_names,
        args,
        run_dir,
    )
    summary = {
        "dataset": dataset_name,
        "method": "structured_evidence_only",
        "model_class": "MyStructuredModel",
        "protocol_scope": strict_protocol_info.get("strict_scope", "strict_dev_encoder") if strict_protocol_info.get("enabled") else "standard",
        "strict_protocol": strict_protocol_info,
        "development_only": bool(args.development_only),
        "strict_encoder_bank": strict_encoder_bank_info,
        "input": data_source.get("input"),
        "data_source": data_source,
        "run_dir": str(run_dir),
        "seed": args.seed,
        "device": str(device),
        "evidence_mode": args.evidence_mode,
        "price_features": list(price_features),
        "num_price_features": len(price_features),
        "timeseries_tokenizer": args.timeseries_tokenizer,
        "multi_timeseries_tokenizers": args.multi_timeseries_tokenizers,
        "patch_len": args.patch_len,
        "patch_stride": args.patch_stride,
        "phase_period": args.phase_period,
        "frequency_mode": args.frequency_mode,
        "fusion_mode": args.fusion_mode,
        "event_mode": args.event_mode,
        "event_text_embeddings": event_text_info,
        "summary_text_mode": args.summary_text_mode,
        "summary_text_embeddings": summary_text_info,
        "event_context_mode": args.event_context_mode,
        "event_context_features": event_context_info,
        "init_checkpoint": init_checkpoint_info,
        "freeze_info": freeze_info,
        "sizes": {split: len(ds) for split, ds in datasets.items()},
        "class_names": list(class_names),
        "train_class_freq": datasets["train"].class_freq.tolist(),
        "pruned_modules": [
            "legacy_frequency_token_branch",
            *(["gate_fusion"] if args.fusion_mode == "append" else []),
            "learnable_retrieval_memory",
            "masked_reconstruction_ttt",
            "event_stats_residual",
            "supervised_contrastive_retrieval_loss",
        ],
        "active_modules": [
            *(["multi_timeseries_tokenizer_branches"] if args.multi_timeseries_tokenizers else []),
            *(["samplewise_softmax_modality_gate"] if args.fusion_mode == "gated_append" else []),
            *(["gated_attention_inspired_sigmoid_modality_gate"] if args.fusion_mode == "sigmoid_gated_append" else []),
            *(["modality_token_transformer_fusion"] if args.fusion_mode == "token_transformer" else []),
            *(["branch_supervised_average_fusion"] if args.fusion_mode == "branch_average" else []),
            *(["branch_supervised_residual_fusion"] if args.fusion_mode == "branch_residual" else []),
            *(["train_time_event_context_adapter"] if args.event_context_mode != "none" else []),
        ],
        "model": {
            "d_model": args.d_model,
            "num_classes": len(class_names),
            "seq_len": args.seq_len,
            "price_features": list(price_features),
            "num_price_features": len(price_features),
            "n_heads": args.n_heads,
            "layers": args.layers,
            "dropout": args.dropout,
            "timeseries_tokenizer": args.timeseries_tokenizer,
            "multi_timeseries_tokenizers": args.multi_timeseries_tokenizers,
            "patch_len": args.patch_len,
            "patch_stride": args.patch_stride,
            "phase_period": args.phase_period,
            "frequency_mode": args.frequency_mode,
            "fusion_mode": args.fusion_mode,
            "event_mode": args.event_mode,
            "event_text_embedding_dim": args.event_text_embedding_dim,
            "summary_text_mode": args.summary_text_mode,
            "summary_text_embedding_dim": args.summary_text_embedding_dim,
            "event_context_mode": args.event_context_mode,
            "event_context_dim": args.event_context_dim,
            "gate_context": args.gate_context,
            "gate_floor": args.gate_floor,
            "gate_init_bias": args.gate_init_bias,
            "branch_aux_lambda": args.branch_aux_lambda,
            "branch_diversity_lambda": args.branch_diversity_lambda,
            "branch_alpha_mode": args.branch_alpha_mode,
            "branch_residual_scale": args.branch_residual_scale,
            "branch_null_reference": args.branch_null_reference,
        },
        "optimization": {
            "epochs_requested": args.epochs,
            "epochs_ran": len(history),
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "loss_type": args.loss_type,
            "gate_sparsity_lambda": args.gate_sparsity_lambda,
            "branch_aux_lambda": args.branch_aux_lambda,
            "branch_diversity_lambda": args.branch_diversity_lambda,
            "branch_alpha_mode": args.branch_alpha_mode,
            "init_checkpoint": args.init_checkpoint,
            "max_train_batches": args.max_train_batches,
            "max_eval_batches": args.max_eval_batches,
        },
        "best_epoch": best_epoch,
        "best_val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_metric_scope": test_metric_scope,
        "test_gate_stats": test_gate_stats,
        "branch_diagnostics": branch_diagnostics,
        "history": history,
        "runtime_seconds": time.time() - run_started_at,
    }
    write_json(run_dir / "summary.json", summary)
    print(
        json.dumps(
            {
                "saved": str(run_dir / "summary.json"),
                "best_val_metrics": val_metrics,
                "test_metric_scope": test_metric_scope,
                "strict_encoder_bank": strict_encoder_bank_info,
            },
            ensure_ascii=True,
            allow_nan=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
