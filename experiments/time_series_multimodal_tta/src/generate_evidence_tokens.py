from __future__ import annotations

import argparse
import json
import pickle as pkl
from pathlib import Path

import numpy as np

from evidence_schema import (
    SCHEMA_VERSION,
    features_for_dataset,
    sample_id_for,
    state_to_tokens,
    task_name_for,
    validate_state_payload,
)


REPO_ROOT = Path(__file__).resolve().parents[3]


def load_domain_arrays(dataset: str):
    domain, subset = dataset.split("_", 1)

    if domain == "weather":
        root = REPO_ROOT / "dataset" / "weather"
        indices = np.asarray(pkl.load((root / "indices.pkl").open("rb")), dtype=np.int64)
        ts = np.asarray(pkl.load((root / f"time_series_{subset}.pkl").open("rb")), dtype=np.float64)
        return domain, subset, indices, ts, 24

    if domain == "finance":
        root = REPO_ROOT / "dataset" / "finance"
        indices = np.asarray(pkl.load((root / "indices.pkl").open("rb")), dtype=np.int64)
        ts = np.asarray(pkl.load((root / "time_series.pkl").open("rb"))[:, 1:], dtype=np.float64)
        return domain, subset, indices, ts, 20

    if domain == "healthcare":
        root = REPO_ROOT / "dataset" / "healthcare"
        indices = np.asarray(pkl.load((root / f"indices_{subset}.pkl").open("rb")), dtype=np.int64)
        ts = np.asarray(pkl.load((root / f"time_series_{subset}.pkl").open("rb"))[:, 1:], dtype=np.float64)
        return domain, subset, indices, ts, 20

    raise ValueError(f"Unsupported dataset: {dataset}")


def safe_slope(values: np.ndarray) -> float:
    x = np.arange(len(values), dtype=np.float64)
    if len(values) < 2 or np.allclose(values, values[0]):
        return 0.0
    return float(np.polyfit(x, values, deg=1)[0])


def quantile_level(value: float, low: float, high: float) -> str:
    if value <= low:
        return "low"
    if value >= high:
        return "high"
    return "mid"


def trend_name(delta: float, scale: float) -> str:
    threshold = max(scale * 0.15, 1e-8)
    if delta > threshold:
        return "rising"
    if delta < -threshold:
        return "falling"
    return "stable"


def strength_name(score: float) -> str:
    if score >= 1.25:
        return "high"
    if score >= 0.55:
        return "medium"
    return "low"


def support_for_feature(domain: str, subset: str, feature: str, level: str, trend: str, slope: float) -> str:
    if domain == "weather":
        if feature == "humidity" and (level == "high" or trend == "rising"):
            return "rain"
        if feature == "pressure" and trend == "falling":
            return "rain"
        if feature == "wind_speed" and level == "high":
            return "rain"
        if feature == "humidity" and level == "low":
            return "not_rain"
        if feature == "pressure" and trend == "rising":
            return "not_rain"
        return "neutral"

    if domain == "finance":
        target = "increase" if slope > 0 else "decrease"
        if feature == "vix":
            target = "decrease" if trend == "rising" else "increase"
        if abs(slope) < 1e-8 or trend == "stable":
            return "neutral"
        return target

    if subset == "positive":
        if "positive" in feature and (level == "high" or trend == "rising"):
            return "exceed"
        if "positive" in feature and level == "low":
            return "not_exceed"
        return "neutral"

    if feature == "mortality_ratio" and (level == "high" or trend == "rising"):
        return "exceed"
    if feature == "mortality_ratio" and level == "low":
        return "not_exceed"
    if feature in {"influenza_deaths", "pneumonia_deaths"} and trend == "rising":
        return "exceed"
    return "neutral"


def feature_stats(ts: np.ndarray):
    return {
        j: {
            "low": float(np.nanquantile(ts[:, j], 0.33)),
            "high": float(np.nanquantile(ts[:, j], 0.67)),
            "scale": float(np.nanstd(ts[:, j]) + 1e-8),
        }
        for j in range(ts.shape[1])
    }


def build_evidence_state(dataset: str, domain: str, subset: str, sample_key: int, window: np.ndarray, stats: dict, top_k: int):
    evidence = []
    for j, feature in enumerate(features_for_dataset(dataset)):
        values = window[:, j]
        first = float(values[0])
        last = float(values[-1])
        mean = float(np.nanmean(values))
        delta = last - first
        slope = safe_slope(values)
        level = quantile_level(last, stats[j]["low"], stats[j]["high"])
        trend = trend_name(delta, stats[j]["scale"])
        support = support_for_feature(domain, subset, feature, level, trend, slope)
        score = abs(delta) / stats[j]["scale"]

        evidence.append(
            {
                "feature": feature,
                "time_span": f"t-{len(values) - 1}:t0",
                "level": level,
                "trend": trend,
                "start": round(first, 4),
                "end": round(last, 4),
                "mean": round(mean, 4),
                "delta": round(delta, 4),
                "support": support,
                "strength": strength_name(score),
                "score": round(float(score), 4),
            }
        )

    evidence.sort(key=lambda row: row["score"], reverse=True)
    kept = evidence[:top_k]
    non_neutral = [row for row in kept if row["support"] != "neutral"]
    uncertainty = "high" if not non_neutral else "medium" if len(set(row["support"] for row in non_neutral)) > 1 else "low"

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "sample_id": sample_id_for(dataset, sample_key),
        "task": task_name_for(dataset),
        "evidence": kept,
        "counter_evidence": [],
        "uncertainty": uncertainty,
    }


def write_outputs(dataset: str, variant: str, top_k: int):
    domain, subset, indices, ts, seq_len = load_domain_arrays(dataset)
    stats = feature_stats(ts)
    token_dir = REPO_ROOT / "artifacts" / "evidence_tokens" / dataset / variant
    state_dir = REPO_ROOT / "artifacts" / "evidence_states" / dataset / variant
    token_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for pos, sample_key in enumerate(indices):
        start = int(sample_key) if domain == "weather" else pos
        window = ts[start:start + seq_len]
        if len(window) < seq_len:
            continue

        state = build_evidence_state(dataset, domain, subset, int(sample_key), window, stats, top_k)
        errors = validate_state_payload(dataset, state, expected_top_k=top_k)
        if errors:
            raise ValueError(f"Invalid evidence state for {dataset} sample {sample_key}: {errors}")
        file_stem = sample_id_for(dataset, int(sample_key))
        (token_dir / f"{file_stem}.txt").write_text(state_to_tokens(state), encoding="utf-8")
        (state_dir / f"{file_stem}.json").write_text(json.dumps(state, ensure_ascii=True, indent=2), encoding="utf-8")
        count += 1

    manifest = {
        "dataset": dataset,
        "variant": variant,
        "source": "deterministic_ts_heuristic",
        "top_k": top_k,
        "num_files": count,
        "token_dir": str(token_dir.relative_to(REPO_ROOT)),
        "state_dir": str(state_dir.relative_to(REPO_ROOT)),
    }
    (state_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=True, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=True, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Generate compact, auditable TimeCAP evidence tokens.")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=[
            "weather_ny",
            "weather_sf",
            "weather_hs",
            "finance_sp500",
            "finance_nikkei",
            "healthcare_positive",
            "healthcare_mortality",
        ],
    )
    parser.add_argument("--variant", default="heuristic_v1")
    parser.add_argument("--top_k", type=int, default=4)
    args = parser.parse_args()
    write_outputs(args.dataset, args.variant, args.top_k)


if __name__ == "__main__":
    main()
