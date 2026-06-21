from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = Path(__file__).resolve().parent
FNSPID_ROOT = SRC_ROOT / "fnspid"
for path in (SRC_ROOT, FNSPID_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evidence_schema import supports_for_dataset
from generate_evidence_tokens import load_domain_arrays, write_outputs
from train_timecap_finance_logreg import (
    LABEL_FILE,
    TARGET_COL,
    engineer_event_context_features,
    load_event_features,
)


DATASETS = (
    "weather_ny",
    "weather_sf",
    "weather_hs",
    "healthcare_mortality",
    "healthcare_positive",
    "finance_sp500",
    "finance_nikkei",
)

DEFAULT_OUTPUT = REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "data" / "timecap" / "evidence_context_features.npz"
DEFAULT_FINANCE_EVENT_TOKENS = REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "data" / "timecap" / "finance_controlled_event_tokens.npz"


def split_positions(n: int) -> dict[str, np.ndarray]:
    num_train = int(n * 0.6)
    num_test = int(n * 0.2)
    num_val = n - num_train - num_test
    return {
        "train": np.arange(num_train),
        "val": np.arange(num_train, num_train + num_val),
        "test": np.arange(num_train + num_val, num_train + num_val + num_test),
    }


def weather_positions(n: int, seq_len: int = 24) -> np.ndarray:
    seq_len_day = seq_len // 24
    return np.arange(max(0, n - seq_len_day))


def split_for_position(position: int, n: int, *, weather: bool = False) -> str:
    num_train = int(n * 0.6)
    num_test = int(n * 0.2)
    num_val = n - num_train - num_test
    shift = 1 if weather else 0
    if position < num_train - shift:
        return "train"
    if position < num_train + num_val - shift:
        return "val"
    return "test"


def state_path(evidence_root: Path, dataset: str, variant: str, sample_id: str) -> Path:
    return evidence_root / dataset / variant / f"{sample_id}.json"


def ensure_evidence_states(dataset: str, evidence_root: Path, variant: str, top_k: int) -> None:
    dataset_root = evidence_root / dataset / variant
    manifest = dataset_root / "manifest.json"
    if manifest.exists():
        return
    write_outputs(dataset, variant, top_k)


def support_sign(dataset: str, support: str) -> float:
    positive = {"rain", "exceed", "increase"}
    negative = {"not_rain", "not_exceed", "decrease"}
    if support in positive:
        return 1.0
    if support in negative:
        return -1.0
    return 0.0


def encode_state_features(dataset: str, state: dict) -> tuple[np.ndarray, list[str]]:
    supports = sorted(supports_for_dataset(dataset))
    trends = ("falling", "stable", "rising")
    strengths = ("low", "medium", "high")
    uncertainty = ("low", "medium", "high")
    rows = state.get("evidence", [])
    n = max(1, len(rows))
    values: list[float] = []
    names: list[str] = []

    for support in supports:
        score_sum = sum(float(row.get("score", 0.0)) for row in rows if row.get("support") == support)
        count = sum(1 for row in rows if row.get("support") == support)
        values.extend([count / n, score_sum / n])
        names.extend([f"support_count_{support}", f"support_score_{support}"])

    signed = [support_sign(dataset, str(row.get("support", "neutral"))) * float(row.get("score", 0.0)) for row in rows]
    values.extend([
        float(np.sum(signed)) / n if signed else 0.0,
        float(np.max(signed)) if signed else 0.0,
        float(np.min(signed)) if signed else 0.0,
    ])
    names.extend(["support_signed_mean", "support_signed_max", "support_signed_min"])

    for trend in trends:
        values.append(sum(1 for row in rows if row.get("trend") == trend) / n)
        names.append(f"trend_count_{trend}")
    for strength in strengths:
        values.append(sum(1 for row in rows if row.get("strength") == strength) / n)
        names.append(f"strength_count_{strength}")
    for item in uncertainty:
        values.append(1.0 if state.get("uncertainty") == item else 0.0)
        names.append(f"uncertainty_{item}")

    deltas = np.asarray([float(row.get("delta", 0.0)) for row in rows], dtype=np.float32)
    scores = np.asarray([float(row.get("score", 0.0)) for row in rows], dtype=np.float32)
    values.extend([
        float(deltas.mean()) if len(deltas) else 0.0,
        float(deltas.std()) if len(deltas) else 0.0,
        float(scores.mean()) if len(scores) else 0.0,
        float(scores.max()) if len(scores) else 0.0,
    ])
    names.extend(["evidence_delta_mean", "evidence_delta_std", "evidence_score_mean", "evidence_score_max"])
    return np.asarray(values, dtype=np.float32), names


def build_weather_healthcare(dataset: str, data_root: Path, evidence_root: Path, variant: str, top_k: int):
    ensure_evidence_states(dataset, evidence_root, variant, top_k)
    domain, _subset, indices, ts, seq_len = load_domain_arrays(dataset)
    positions = weather_positions(len(indices), seq_len) if domain == "weather" else np.arange(len(indices))
    rows = []
    feature_names = None
    for position in positions:
        sample_key = int(indices[int(position)])
        sample_id = f"{dataset}_{sample_key}"
        state_sample_id = f"{dataset.split('_', 1)[1]}_{sample_key}" if domain == "weather" else f"{sample_key}_{dataset.split('_', 1)[1]}"
        path = state_path(evidence_root, dataset, variant, state_sample_id)
        if not path.exists():
            raise FileNotFoundError(f"Missing evidence state: {path}")
        state = json.loads(path.read_text(encoding="utf-8"))
        state_features, state_names = encode_state_features(dataset, state)
        start = sample_key if domain == "weather" else int(position)
        window = np.asarray(ts[start:start + seq_len], dtype=np.float32)
        delta = window[-1] - window[0]
        scale = window.std(axis=0) + 1e-6
        ts_features = np.asarray(
            [
                float(np.mean(delta / scale)),
                float(np.std(delta / scale)),
                float(np.max(delta / scale)),
                float(np.min(delta / scale)),
                float(np.mean(window[-1])),
                float(np.std(window[-1])),
            ],
            dtype=np.float32,
        )
        ts_names = [
            "ts_delta_scaled_mean",
            "ts_delta_scaled_std",
            "ts_delta_scaled_max",
            "ts_delta_scaled_min",
            "ts_last_mean",
            "ts_last_std",
        ]
        feature = np.concatenate([state_features, ts_features]).astype(np.float32)
        names = state_names + ts_names
        if feature_names is None:
            feature_names = names
        rows.append(
            {
                "dataset": dataset,
                "sample_id": sample_id,
                "position": int(position),
                "split": split_for_position(int(position), len(indices), weather=(domain == "weather")),
                "feature": feature,
            }
        )
    return rows, feature_names or []


def build_finance(dataset: str, data_root: Path, event_token_path: Path):
    root = data_root / "finance"
    indices = np.asarray(pickle.load((root / "indices.pkl").open("rb")), dtype=np.int64)
    raw = pickle.load((root / "time_series.pkl").open("rb"))
    series = np.asarray(raw[:, 1:], dtype=np.float32)
    labels = np.asarray(pickle.load((root / LABEL_FILE[dataset]).open("rb")), dtype=np.int64)
    windows = np.stack([series[pos:pos + 20] for pos in range(len(labels))]).astype(np.float32)
    event_all, event_feature_names, _info = load_event_features(event_token_path, dataset, np.arange(len(labels)))
    features, feature_names = engineer_event_context_features(
        windows,
        TARGET_COL[dataset],
        event_all,
        event_feature_names,
    )
    positions = split_positions(len(labels))
    split_by_position = {int(pos): split for split, idx in positions.items() for pos in idx}
    rows = []
    for position in range(len(labels)):
        rows.append(
            {
                "dataset": dataset,
                "sample_id": f"{dataset}_{int(indices[position])}",
                "position": int(position),
                "split": split_by_position[int(position)],
                "feature": features[position].astype(np.float32),
            }
        )
    return rows, list(feature_names)


def write_bank(rows_by_dataset: dict[str, list[dict]], names_by_dataset: dict[str, list[str]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    datasets = []
    sample_ids = []
    positions = []
    splits = []
    feature_dim = []
    row_start = []
    row_count = []
    flat_features = []
    flat_feature_names = []
    feature_name_start = []
    feature_name_count = []
    cursor = 0
    name_cursor = 0
    for dataset, rows in rows_by_dataset.items():
        names = names_by_dataset[dataset]
        datasets.append(dataset)
        row_start.append(cursor)
        row_count.append(len(rows))
        feature_dim.append(len(names))
        feature_name_start.append(name_cursor)
        feature_name_count.append(len(names))
        flat_feature_names.extend(names)
        name_cursor += len(names)
        for row in rows:
            sample_ids.append(row["sample_id"])
            positions.append(row["position"])
            splits.append(row["split"])
            flat_features.extend([float(value) for value in row["feature"]])
        cursor += len(rows)
    features = np.asarray(flat_features, dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Evidence-context features contain NaN or inf.")
    np.savez_compressed(
        output,
        datasets=np.asarray(datasets),
        sample_ids=np.asarray(sample_ids),
        positions=np.asarray(positions, dtype=np.int64),
        splits=np.asarray(splits),
        feature_dim=np.asarray(feature_dim, dtype=np.int64),
        row_start=np.asarray(row_start, dtype=np.int64),
        row_count=np.asarray(row_count, dtype=np.int64),
        features=features,
        feature_names=np.asarray(flat_feature_names),
        feature_name_start=np.asarray(feature_name_start, dtype=np.int64),
        feature_name_count=np.asarray(feature_name_count, dtype=np.int64),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build unified deterministic evidence-context features for TimeCAP datasets.")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--data_root", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--evidence_root", type=Path, default=REPO_ROOT / "artifacts" / "evidence_states")
    parser.add_argument("--evidence_variant", default="heuristic_v1")
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--finance_event_token_path", type=Path, default=DEFAULT_FINANCE_EVENT_TOKENS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected = [item.strip() for item in args.datasets.split(",") if item.strip()]
    rows_by_dataset = {}
    names_by_dataset = {}
    for dataset in selected:
        if dataset.startswith("finance_"):
            rows, names = build_finance(dataset, args.data_root, args.finance_event_token_path)
        else:
            rows, names = build_weather_healthcare(dataset, args.data_root, args.evidence_root, args.evidence_variant, args.top_k)
        rows_by_dataset[dataset] = rows
        names_by_dataset[dataset] = names
    write_bank(rows_by_dataset, names_by_dataset, args.output)
    print(json.dumps({
        "saved": str(args.output),
        "datasets": {dataset: {"rows": len(rows_by_dataset[dataset]), "dim": len(names_by_dataset[dataset])} for dataset in selected},
    }, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
