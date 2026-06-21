from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DATA_ROOT = REPO_ROOT / "dataset"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "runs_fnspid_structured"
DEFAULT_EVENT_TOKENS = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "timecap"
    / "finance_controlled_event_tokens.npz"
)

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
TARGET_COL = {"finance_sp500": 0, "finance_nikkei": 2}
LABEL_FILE = {"finance_sp500": "labels_sp500.pkl", "finance_nikkei": "labels_nikkei.pkl"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train the TimeCAP-finance final head with explicit modalities: "
            "time-domain price features, frequency-domain features, rule-based "
            "event tokens, and optional GPT-summary TF-IDF text. Model selection "
            "uses validation macro-F1."
        )
    )
    parser.add_argument("--timecap_dataset", choices=sorted(TARGET_COL), required=True)
    parser.add_argument("--timecap_data_root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--run_name", default=None)
    parser.add_argument(
        "--modalities",
        default="price,freq,price_freq",
        help=(
            "Comma-separated subset of: price,freq,event,price_freq,price_event,"
            "freq_event,price_freq_event,evctx,price_evctx,freq_evctx,"
            "price_freq_evctx,text,price_text,freq_text,event_text,evctx_text,"
            "price_freq_text,price_event_text,price_evctx_text,freq_event_text,"
            "freq_evctx_text,price_freq_event_text,price_freq_evctx_text,combo,"
            "expert_gate. "
            "combo is an alias for price_text."
        ),
    )
    parser.add_argument(
        "--event_token_path",
        default=str(DEFAULT_EVENT_TOKENS),
        help="Optional .npz built by build_timecap_finance_event_tokens.py.",
    )
    parser.add_argument(
        "--c_grid",
        default="0.001,0.003,0.01,0.03,0.1,0.3,1,3,10",
        help="Comma-separated LogisticRegression C values.",
    )
    parser.add_argument(
        "--expert_market_c_grid",
        default=None,
        help="Optional C grid for expert_gate market expert. Defaults to --c_grid.",
    )
    parser.add_argument(
        "--expert_context_c_grid",
        default=None,
        help="Optional C grid for expert_gate context expert. Defaults to --c_grid.",
    )
    parser.add_argument(
        "--expert_gate_grid",
        default="0,0.25,0.5,0.75,1",
        help=(
            "Comma-separated context-expert mixture weights for expert_gate. "
            "final_prob=(1-w)*market_prob+w*context_prob."
        ),
    )
    parser.add_argument(
        "--expert_gate_min_context_delta",
        type=float,
        default=0.02,
        help=(
            "Minimum validation macro-F1 gain over the context expert required "
            "before an expert gate may mix in the market expert. If unmet, the "
            "candidate falls back to the context expert."
        ),
    )
    parser.add_argument(
        "--expert_market_mode",
        default="price_freq",
        help="Feature mode used by the market expert in expert_* gate ablations.",
    )
    parser.add_argument(
        "--expert_context_mode",
        default="evctx",
        help="Feature mode used by the event-context expert in expert_* gate ablations.",
    )
    parser.add_argument(
        "--enable_test_time_incontext_tta",
        action="store_true",
        default=False,
        help=(
            "Apply offline in-context predictions as a test-time-only adapter "
            "after validation has selected the base head. This never loads "
            "validation in-context labels and never retrains the head."
        ),
    )
    parser.add_argument(
        "--test_time_incontext_k",
        type=int,
        default=5,
        help="Neighbor count tag used in test-time gpt_predict_in-context filenames.",
    )
    parser.add_argument(
        "--test_time_incontext_prediction_dir",
        default=None,
        help=(
            "Directory containing test-time k*_ref.txt in-context predictions. "
            "Defaults to finance/gpt_predict_in-context."
        ),
    )
    parser.add_argument(
        "--test_time_incontext_weight",
        type=float,
        default=0.05,
        help=(
            "Fixed probability mixture weight for test-time in-context TTA. "
            "This is not selected on validation or test labels."
        ),
    )
    parser.add_argument(
        "--test_time_incontext_label_confidence",
        type=float,
        default=0.5,
        help="Confidence assigned to hard in-context labels before test-time TTA mixing.",
    )
    parser.add_argument(
        "--test_time_incontext_guard_mode",
        choices=["none", "agreement", "low_confidence", "agreement_or_low_confidence"],
        default="agreement_or_low_confidence",
        help=(
            "Fixed unsupervised guard for test-time in-context TTA. The default accepts "
            "LLM/in-context evidence only when it agrees with the base prediction or "
            "the base confidence is below --test_time_incontext_base_confidence_threshold."
        ),
    )
    parser.add_argument(
        "--test_time_incontext_base_confidence_threshold",
        type=float,
        default=0.35,
        help="Base max-probability threshold used by low-confidence in-context guard modes.",
    )
    parser.add_argument("--enable_tda_cache", action="store_true", default=False)
    parser.add_argument("--tda_cache_k_values", default="10")
    parser.add_argument("--tda_cache_alpha_values", default="0,0.05,0.1,0.2")
    parser.add_argument("--tda_cache_temperature_values", default="0.05")
    parser.add_argument("--tda_cache_confidence_threshold_values", default="0.0,0.45,0.55,0.65")
    parser.add_argument(
        "--tda_cache_guard_modes",
        default="none,agreement,low_confidence,agreement_or_low_confidence",
        help=(
            "Comma-separated unsupervised sample guards for finance TDA/cache. "
            "agreement requires cache/base argmax agreement; low_confidence requires "
            "base confidence below a selected threshold."
        ),
    )
    parser.add_argument("--tda_cache_base_confidence_threshold_values", default="0.35,0.45,0.55,0.65")
    parser.add_argument(
        "--tda_cache_selection_min_delta",
        type=float,
        default=0.05,
        help=(
            "Minimum validation macro-F1 gain over the base head required before a "
            "non-zero finance TDA/cache mixture is selected. If the gain is smaller, "
            "TDA is kept enabled but falls back to alpha=0."
        ),
    )
    parser.add_argument(
        "--tda_cache_text_weight",
        type=float,
        default=0.25,
        help="Weight for the normalized summary TF-IDF block in finance TDA cache embeddings.",
    )
    parser.add_argument(
        "--tda_cache_final_cache_splits",
        default="train",
        help="Comma-separated labeled splits used to build the final test-time finance TDA cache after validation selection.",
    )
    parser.add_argument("--max_text_features", type=int, default=3000)
    parser.add_argument("--min_text_df", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--include_plain", action="store_true", default=False)
    parser.add_argument(
        "--calibration_grid",
        default="1.0",
        help=(
            "Comma-separated class-bias strengths selected on validation macro-F1. "
            "1.0 leaves probabilities unchanged; values >1 amplify val/train "
            "class-prior correction."
        ),
    )
    parser.add_argument(
        "--selection_strategy",
        choices=["val_f1", "val_auc", "val_f1_prior_penalty"],
        default="val_f1",
        help=(
            "How to select among candidate heads without using test labels. "
            "val_f1 is the historical behavior; val_auc is a ranking-oriented "
            "selector; val_f1_prior_penalty subtracts a train-prior prediction "
            "distribution penalty from validation macro-F1."
        ),
    )
    parser.add_argument(
        "--prior_penalty_strength",
        type=float,
        default=0.0,
        help="Penalty strength for --selection_strategy val_f1_prior_penalty.",
    )
    return parser.parse_args()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def split_positions(n: int) -> dict[str, np.ndarray]:
    num_train = int(n * 0.6)
    num_test = int(n * 0.2)
    num_val = n - num_train - num_test
    return {
        "train": np.arange(num_train),
        "val": np.arange(num_train, num_train + num_val),
        "test": np.arange(num_train + num_val, num_train + num_val + num_test),
    }


def load_finance_arrays(dataset: str, data_root: str | Path):
    root = Path(data_root) / "finance"
    indices = np.asarray(pickle.load((root / "indices.pkl").open("rb")), dtype=np.int64)
    raw = pickle.load((root / "time_series.pkl").open("rb"))
    series = np.asarray(raw[:, 1:], dtype=np.float32)
    labels = np.asarray(pickle.load((root / LABEL_FILE[dataset]).open("rb")), dtype=np.int64)
    if len(indices) != len(labels):
        raise ValueError(f"indices/labels length mismatch: {len(indices)} != {len(labels)}")
    windows = np.stack([series[pos : pos + 20] for pos in range(len(labels))]).astype(np.float32)
    return root, indices, windows, labels


def load_summaries(root: Path, positions: np.ndarray) -> np.ndarray:
    summary_root = root / "gpt_summary"
    texts = []
    for pos in positions:
        path = summary_root / f"{int(pos)}.txt"
        texts.append(path.read_text(errors="ignore") if path.exists() else "")
    return np.asarray(texts, dtype=object)


def load_event_features(path: str | Path, dataset: str, positions: np.ndarray) -> tuple[np.ndarray, tuple[str, ...], dict]:
    event_path = Path(path)
    if not event_path.exists():
        raise FileNotFoundError(
            f"Missing event token feature bank: {event_path}. "
            "Run build_timecap_finance_event_tokens.py first or omit event modalities."
        )
    bank = np.load(event_path, allow_pickle=False)
    sample_ids = [str(item) for item in bank["sample_ids"]]
    features = np.asarray(bank["features"], dtype=np.float32)
    feature_names = tuple(str(item) for item in bank["feature_names"])
    if features.ndim != 2:
        raise ValueError(f"event token features must be 2-D, got {features.shape}")
    if features.shape[1] != len(feature_names):
        raise ValueError(
            f"event feature dim/name mismatch: {features.shape[1]} != {len(feature_names)}"
        )
    by_sample_id = {sample_id: idx for idx, sample_id in enumerate(sample_ids)}
    rows = []
    missing = []
    for pos in positions:
        sample_id = f"{dataset}_{int(pos)}"
        row_idx = by_sample_id.get(sample_id)
        if row_idx is None:
            missing.append(sample_id)
            rows.append(np.zeros((features.shape[1],), dtype=np.float32))
        else:
            rows.append(features[row_idx])
    info = {
        "path": str(event_path),
        "feature_dim": int(features.shape[1]),
        "feature_names": list(feature_names),
        "records": int(features.shape[0]),
        "missing": missing[:20],
        "missing_count": int(len(missing)),
    }
    manifest_path = event_path.with_suffix(".manifest.json")
    if manifest_path.exists():
        try:
            info["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            info["manifest_error"] = f"Failed to parse {manifest_path}"
    return np.stack(rows, axis=0).astype(np.float32), feature_names, info


def parse_finance_label_text(text: str) -> int | None:
    first_line = (text or "").strip().splitlines()[0].strip().lower() if (text or "").strip() else ""
    first_line = re.sub(r"^[\"'`*\s]+|[\"'`*\s.。,:：;；]+$", "", first_line)
    aliases = {
        "decrease": 0,
        "down": 0,
        "decline": 0,
        "fall": 0,
        "lower": 0,
        "neutral": 1,
        "stable": 1,
        "flat": 1,
        "no change": 1,
        "increase": 2,
        "up": 2,
        "rise": 2,
        "higher": 2,
    }
    if first_line in aliases:
        return aliases[first_line]
    for label_id, label in sorted(enumerate(TIMECAP_FINANCE_LABEL_NAMES), key=lambda item: len(item[1]), reverse=True):
        if first_line == label or first_line.startswith(label + " ") or first_line.startswith(label + "\t"):
            return int(label_id)
    return None


def smooth_onehot(label_id: int, num_classes: int, confidence: float) -> np.ndarray:
    confidence = float(confidence)
    if confidence >= 1.0:
        probs = np.zeros((num_classes,), dtype=np.float64)
        probs[int(label_id)] = 1.0
        return probs
    if confidence <= 1.0 / max(num_classes, 1):
        raise ValueError(
            f"--test_time_incontext_label_confidence must be in (1/num_classes, 1], got {confidence}"
        )
    off_value = (1.0 - confidence) / float(num_classes - 1)
    probs = np.full((num_classes,), off_value, dtype=np.float64)
    probs[int(label_id)] = confidence
    return probs


def load_test_time_incontext_probs(
    prediction_dir: str | Path,
    dataset: str,
    positions: np.ndarray,
    incontext_k: int,
    label_confidence: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    pred_dir = Path(prediction_dir)
    num_classes = len(TIMECAP_FINANCE_LABEL_NAMES)
    probs = np.zeros((len(positions), num_classes), dtype=np.float64)
    available = np.zeros((len(positions),), dtype=bool)
    rows = []
    missing = []
    invalid = []
    market = dataset.replace("finance_", "")
    for row_idx, pos in enumerate(positions):
        path = pred_dir / f"k{int(incontext_k)}_{int(pos)}_{market}_ref.txt"
        if not path.exists():
            alt_path = pred_dir / f"k{int(incontext_k)}_{int(pos)}_{market}_ref_int.txt"
            path = alt_path if alt_path.exists() else path
        if not path.exists():
            missing.append(f"{dataset}_{int(pos)}")
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        label_id = parse_finance_label_text(text)
        if label_id is None:
            invalid.append(str(path))
            continue
        probs[row_idx] = smooth_onehot(label_id, num_classes, label_confidence)
        available[row_idx] = True
        rows.append(
            {
                "sample_id": f"{dataset}_{int(pos)}",
                "position": int(pos),
                "path": str(path),
                "label_id": int(label_id),
                "label": TIMECAP_FINANCE_LABEL_NAMES[int(label_id)],
                "prob": [float(value) for value in probs[row_idx]],
            }
        )
    info = {
        "path": str(pred_dir),
        "incontext_k": int(incontext_k),
        "label_confidence": float(label_confidence),
        "records": int(len(rows)),
        "coverage": float(available.mean()) if len(available) else 0.0,
        "missing_count": int(len(missing)),
        "invalid_count": int(len(invalid)),
        "missing": missing[:20],
        "invalid": invalid[:20],
        "split": "test",
    }
    return probs, available, info


def apply_test_time_incontext_tta(
    base_prob: np.ndarray,
    incontext_prob: np.ndarray,
    available: np.ndarray,
    weight: float,
    accepted: np.ndarray | None = None,
) -> np.ndarray:
    if not 0.0 <= float(weight) <= 1.0:
        raise ValueError(f"--test_time_incontext_weight must be in [0, 1], got {weight}")
    adjusted = np.asarray(base_prob, dtype=np.float64).copy()
    mask = np.asarray(available, dtype=bool)
    if accepted is not None:
        mask = mask & np.asarray(accepted, dtype=bool)
    if mask.any() and float(weight) > 0.0:
        adjusted[mask] = (1.0 - float(weight)) * adjusted[mask] + float(weight) * np.asarray(
            incontext_prob, dtype=np.float64
        )[mask]
        adjusted = adjusted / adjusted.sum(axis=1, keepdims=True).clip(min=1e-8)
    return adjusted


def test_time_incontext_acceptance(
    base_prob: np.ndarray,
    incontext_prob: np.ndarray,
    available: np.ndarray,
    mode: str,
    base_confidence_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if not 0.0 <= float(base_confidence_threshold) <= 1.0:
        raise ValueError(
            "--test_time_incontext_base_confidence_threshold must be in [0, 1], "
            f"got {base_confidence_threshold}"
        )
    base_prob = np.asarray(base_prob, dtype=np.float64)
    incontext_prob = np.asarray(incontext_prob, dtype=np.float64)
    available = np.asarray(available, dtype=bool)
    base_pred = np.argmax(base_prob, axis=1)
    incontext_pred = np.argmax(incontext_prob, axis=1)
    base_confidence = np.max(base_prob, axis=1)
    agreement = base_pred == incontext_pred
    low_confidence = base_confidence <= float(base_confidence_threshold)
    if mode == "none":
        accepted = available.copy()
    elif mode == "agreement":
        accepted = available & agreement
    elif mode == "low_confidence":
        accepted = available & low_confidence
    elif mode == "agreement_or_low_confidence":
        accepted = available & (agreement | low_confidence)
    else:
        raise ValueError(f"Unsupported --test_time_incontext_guard_mode: {mode}")

    reasons: list[str] = []
    for idx in range(len(available)):
        if not available[idx]:
            reasons.append("unavailable")
        elif not accepted[idx]:
            reasons.append("rejected")
        elif agreement[idx] and low_confidence[idx]:
            reasons.append("agreement_and_low_confidence")
        elif agreement[idx]:
            reasons.append("agreement")
        elif low_confidence[idx]:
            reasons.append("low_confidence")
        else:
            reasons.append("accepted")
    return accepted, base_confidence, incontext_pred, reasons


def engineer_price_features(windows: np.ndarray, target_col: int) -> np.ndarray:
    eps = 1e-8
    returns = np.diff(np.log(np.maximum(windows, eps)), axis=1)
    relative = windows / (windows[:, 0:1, :] + eps) - 1.0

    blocks = [returns.reshape(len(windows), -1), relative.reshape(len(windows), -1)]
    for arr in (returns, relative[:, 1:, :]):
        blocks.extend(
            [
                arr.mean(axis=1),
                arr.std(axis=1),
                arr.min(axis=1),
                arr.max(axis=1),
                arr[:, -1, :],
                arr[:, -3:, :].mean(axis=1),
                arr[:, -5:, :].mean(axis=1),
                arr[:, -10:, :].mean(axis=1),
            ]
        )

    target = windows[:, :, target_col]
    target_returns = returns[:, :, target_col]
    blocks.extend(
        [
            ((target[:, -1] - target[:, 0]) / (target[:, 0] + eps)).reshape(-1, 1),
            target_returns.mean(axis=1, keepdims=True),
            target_returns.std(axis=1, keepdims=True),
            target_returns[:, -1:],
            target_returns[:, -3:].mean(axis=1, keepdims=True),
            target_returns[:, -5:].mean(axis=1, keepdims=True),
            ((target[:, -1] - target[:, -5]) / (target[:, -5] + eps)).reshape(-1, 1),
            ((target[:, -1] - target[:, -10]) / (target[:, -10] + eps)).reshape(-1, 1),
        ]
    )
    return np.concatenate(blocks, axis=1).astype(np.float32)


def engineer_frequency_features(windows: np.ndarray, target_col: int) -> np.ndarray:
    eps = 1e-8
    returns = np.diff(np.log(np.maximum(windows, eps)), axis=1)
    relative = windows / (windows[:, 0:1, :] + eps) - 1.0

    blocks = []
    for signal in (returns, relative[:, 1:, :]):
        centered = signal - signal.mean(axis=1, keepdims=True)
        spectrum = np.fft.rfft(centered, axis=1)
        magnitude = np.abs(spectrum)
        power = magnitude ** 2
        blocks.append(np.log1p(magnitude).reshape(len(windows), -1))

        non_dc = power[:, 1:, :]
        total = non_dc.sum(axis=1) + eps
        num_bins = non_dc.shape[1]
        low_end = max(1, min(2, num_bins))
        mid_end = max(low_end + 1, min(5, num_bins))
        low = non_dc[:, :low_end, :].sum(axis=1) / total
        mid = non_dc[:, low_end:mid_end, :].sum(axis=1) / total if mid_end > low_end else np.zeros_like(total)
        high = non_dc[:, mid_end:, :].sum(axis=1) / total if mid_end < num_bins else np.zeros_like(total)
        blocks.extend([low, mid, high])

        freqs = np.arange(1, num_bins + 1, dtype=np.float32).reshape(1, -1, 1)
        centroid = (non_dc * freqs).sum(axis=1) / total / max(num_bins, 1)
        share = non_dc / total[:, None, :]
        entropy = -(share * np.log(share + eps)).sum(axis=1) / np.log(max(num_bins, 2))
        dominant_bin = np.argmax(non_dc, axis=1).astype(np.float32) / max(num_bins - 1, 1)
        dominant_share = non_dc.max(axis=1) / total
        blocks.extend([centroid, entropy, dominant_bin, dominant_share])

    target_returns = returns[:, :, target_col : target_col + 1]
    target_centered = target_returns - target_returns.mean(axis=1, keepdims=True)
    target_magnitude = np.abs(np.fft.rfft(target_centered, axis=1))
    blocks.append(np.log1p(target_magnitude).reshape(len(windows), -1))
    return np.concatenate(blocks, axis=1).astype(np.float32)


def event_feature_column(
    event_features: np.ndarray,
    event_feature_names: tuple[str, ...],
    name: str,
    default: float = 0.0,
) -> np.ndarray:
    if name not in event_feature_names:
        return np.full((len(event_features),), default, dtype=np.float32)
    return event_features[:, event_feature_names.index(name)].astype(np.float32)


def engineer_event_context_features(
    windows: np.ndarray,
    target_col: int,
    event_features: np.ndarray,
    event_feature_names: tuple[str, ...],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build the finance test-time event context adapter input.

    The adapter keeps the base encoder/data fixed and derives only test-time
    context features: event support, target momentum agreement, and VIX/risk
    regime interactions. It is intentionally deterministic and train-free up to
    the final lightweight head used in this diagnostic script.
    """
    if event_features.shape[1] == 0:
        return np.zeros((len(windows), 0), dtype=np.float32), tuple()

    eps = 1e-8
    returns = np.diff(np.log(np.maximum(windows, eps)), axis=1)
    target = windows[:, :, target_col]
    target_returns = returns[:, :, target_col]
    total_return = ((target[:, -1] - target[:, 0]) / (target[:, 0] + eps)).astype(np.float32)
    momentum_1 = target_returns[:, -1].astype(np.float32)
    momentum_3 = target_returns[:, -3:].mean(axis=1).astype(np.float32)
    momentum_5 = target_returns[:, -5:].mean(axis=1).astype(np.float32)
    momentum_10 = target_returns[:, -10:].mean(axis=1).astype(np.float32)
    vol_5 = target_returns[:, -5:].std(axis=1).astype(np.float32)
    vol_10 = target_returns[:, -10:].std(axis=1).astype(np.float32)

    # VIX is the second TimeCAP finance channel. Rising VIX usually means
    # risk-off pressure, so event confidence should be interpreted by regime.
    vix_returns = returns[:, :, 1] if returns.shape[-1] > 1 else np.zeros_like(target_returns)
    vix_momentum_5 = vix_returns[:, -5:].mean(axis=1).astype(np.float32)
    vix_last = vix_returns[:, -1].astype(np.float32)

    target_direction = event_feature_column(event_features, event_feature_names, "target_direction_margin")
    global_direction = event_feature_column(event_features, event_feature_names, "direction_margin")
    target_net = event_feature_column(event_features, event_feature_names, "target_net_polarity")
    global_net = event_feature_column(event_features, event_feature_names, "net_polarity")
    target_density = event_feature_column(event_features, event_feature_names, "target_event_density")
    event_density = event_feature_column(event_features, event_feature_names, "event_density")
    target_sentences = event_feature_column(event_features, event_feature_names, "target_sentence_count")
    high_vol_event = event_feature_column(event_features, event_feature_names, "has_high_volatility")
    low_vol_event = event_feature_column(event_features, event_feature_names, "has_low_volatility")
    safe_haven = event_feature_column(event_features, event_feature_names, "has_safe_haven")
    oil_demand = event_feature_column(event_features, event_feature_names, "has_oil_demand_concern")
    fx_stress = event_feature_column(event_features, event_feature_names, "has_fx_stress")

    event_direction = np.where(target_sentences > 0, target_direction, global_direction).astype(np.float32)
    event_net = np.where(target_sentences > 0, target_net, global_net).astype(np.float32)
    event_strength = np.abs(event_direction).astype(np.float32)
    event_sign = np.sign(event_direction).astype(np.float32)

    momentum_blocks = {
        "ret_1d": momentum_1,
        "ret_3d_mean": momentum_3,
        "ret_5d_mean": momentum_5,
        "ret_10d_mean": momentum_10,
        "ret_20d": total_return,
    }
    blocks: list[np.ndarray] = [
        event_direction,
        event_net,
        event_strength,
        target_direction,
        global_direction,
        target_density,
        event_density,
        target_sentences,
        vol_5,
        vol_10,
        vix_momentum_5,
        vix_last,
    ]
    names: list[str] = [
        "ctx_event_direction",
        "ctx_event_net_polarity",
        "ctx_event_strength",
        "ctx_target_direction_margin",
        "ctx_global_direction_margin",
        "ctx_target_event_density",
        "ctx_event_density",
        "ctx_target_sentence_count",
        "ctx_target_volatility_5d",
        "ctx_target_volatility_10d",
        "ctx_vix_momentum_5d",
        "ctx_vix_last_return",
    ]

    for name, momentum in momentum_blocks.items():
        momentum_sign = np.sign(momentum).astype(np.float32)
        agreement = (event_sign * momentum_sign).astype(np.float32)
        confirmed = (event_strength * (agreement > 0).astype(np.float32)).astype(np.float32)
        contradicted = (event_strength * (agreement < 0).astype(np.float32)).astype(np.float32)
        blocks.extend(
            [
                momentum,
                event_direction * momentum,
                event_net * momentum,
                agreement,
                confirmed,
                contradicted,
            ]
        )
        names.extend(
            [
                f"ctx_{name}",
                f"ctx_event_direction_x_{name}",
                f"ctx_event_net_x_{name}",
                f"ctx_event_price_agreement_{name}",
                f"ctx_event_confirmed_strength_{name}",
                f"ctx_event_contradicted_strength_{name}",
            ]
        )

    blocks.extend(
        [
            high_vol_event * vix_momentum_5,
            high_vol_event * event_strength,
            low_vol_event * event_strength,
            safe_haven * event_strength,
            oil_demand * event_strength,
            fx_stress * event_strength,
            safe_haven * total_return,
            oil_demand * total_return,
            fx_stress * total_return,
        ]
    )
    names.extend(
        [
            "ctx_high_vol_event_x_vix_5d",
            "ctx_high_vol_event_strength",
            "ctx_low_vol_event_strength",
            "ctx_safe_haven_event_strength",
            "ctx_oil_demand_event_strength",
            "ctx_fx_stress_event_strength",
            "ctx_safe_haven_x_ret_20d",
            "ctx_oil_demand_x_ret_20d",
            "ctx_fx_stress_x_ret_20d",
        ]
    )
    return np.stack(blocks, axis=1).astype(np.float32), tuple(names)


def expand_proba(model: LogisticRegression, proba: np.ndarray, num_classes: int = 3) -> np.ndarray:
    expanded = np.zeros((proba.shape[0], num_classes), dtype=np.float64)
    for idx, class_id in enumerate(model.classes_):
        expanded[:, int(class_id)] = proba[:, idx]
    return expanded


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict:
    metrics = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro")),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "pred_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(y_pred, return_counts=True))},
    }
    if y_prob is not None:
        try:
            metrics["auroc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        except ValueError:
            metrics["auroc"] = float("nan")
    return metrics


def class_prior_bias(y_train: np.ndarray, y_val: np.ndarray, strength: float, num_classes: int = 3) -> np.ndarray:
    train_counts = np.bincount(y_train.astype(int), minlength=num_classes).astype(np.float64) + 1.0
    val_counts = np.bincount(y_val.astype(int), minlength=num_classes).astype(np.float64) + 1.0
    train_prior = train_counts / train_counts.sum()
    val_prior = val_counts / val_counts.sum()
    raw = np.power(val_prior / train_prior, float(strength) - 1.0)
    raw = np.clip(raw, 1e-3, 1e3)
    return raw / raw.mean()


def apply_probability_bias(prob: np.ndarray, bias: np.ndarray) -> np.ndarray:
    adjusted = np.asarray(prob, dtype=np.float64) * np.asarray(bias, dtype=np.float64).reshape(1, -1)
    total = adjusted.sum(axis=1, keepdims=True)
    total[total <= 0.0] = 1.0
    return adjusted / total


def parse_csv_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def parse_csv_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


def parse_csv_strings(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def normalize_rows(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True)
    denom[denom < 1e-8] = 1.0
    return x / denom


def build_tda_cache_matrix(data: dict, split: str, args, state: dict | None = None):
    state = {} if state is None else state
    dense_parts = []
    for key in ("price", "freq", "event_context"):
        scaler_key = f"tda_{key}_scaler"
        scaler = state.get(scaler_key)
        if scaler is None:
            scaler = StandardScaler().fit(data[key]["train"])
            state[scaler_key] = scaler
        dense_parts.append(scaler.transform(data[key][split]))
    dense = np.concatenate(dense_parts, axis=1)
    vectorizer = state.get("tda_text_vectorizer")
    if vectorizer is None:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=3000,
            stop_words="english",
        ).fit(data["text"]["train"])
        state["tda_text_vectorizer"] = vectorizer
    text = vectorizer.transform(data["text"][split]).toarray()
    dense = normalize_rows(np.asarray(dense, dtype=np.float32))
    text = normalize_rows(np.asarray(text, dtype=np.float32)) * float(args.tda_cache_text_weight)
    matrix = np.concatenate([dense, text], axis=1).astype(np.float32)
    return normalize_rows(matrix), state


def finance_cache_probs(
    query_x: np.ndarray,
    cache_x: np.ndarray,
    cache_y: np.ndarray,
    num_classes: int,
    k: int,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray]:
    sim = np.asarray(query_x, dtype=np.float32) @ np.asarray(cache_x, dtype=np.float32).T
    actual_k = min(max(1, int(k)), len(cache_y))
    idx = np.argpartition(-sim, kth=actual_k - 1, axis=1)[:, :actual_k]
    vals = np.take_along_axis(sim, idx, axis=1)
    vals = vals / max(float(temperature), 1e-6)
    vals = vals - vals.max(axis=1, keepdims=True)
    weights = np.exp(vals)
    weights = weights / np.clip(weights.sum(axis=1, keepdims=True), 1e-8, None)
    onehot = np.eye(num_classes, dtype=np.float64)[cache_y[idx].astype(int)]
    probs = np.sum(weights[:, :, None] * onehot, axis=1)
    confidence = probs.max(axis=1)
    return probs, confidence


def apply_finance_tda_cache(
    base_prob: np.ndarray,
    cache_prob: np.ndarray,
    cache_confidence: np.ndarray,
    alpha: float,
    confidence_threshold: float,
    guard_mode: str = "none",
    base_confidence_threshold: float = 0.0,
) -> np.ndarray:
    if float(alpha) == 0.0:
        return np.asarray(base_prob, dtype=np.float64).copy()
    base = np.asarray(base_prob, dtype=np.float64)
    cache = np.asarray(cache_prob, dtype=np.float64)
    cache_conf = np.asarray(cache_confidence, dtype=np.float64)
    base_conf = base.max(axis=1)
    base_pred = np.argmax(base, axis=1)
    cache_pred = np.argmax(cache, axis=1)
    cache_mask = cache_conf >= float(confidence_threshold)
    if guard_mode == "none":
        guard_mask = np.ones_like(cache_mask, dtype=bool)
    elif guard_mode == "agreement":
        guard_mask = base_pred == cache_pred
    elif guard_mode == "low_confidence":
        guard_mask = base_conf <= float(base_confidence_threshold)
    elif guard_mode == "agreement_or_low_confidence":
        guard_mask = (base_pred == cache_pred) | (base_conf <= float(base_confidence_threshold))
    else:
        raise ValueError(f"Unknown finance TDA guard mode: {guard_mode}")
    mask = (cache_mask & guard_mask).astype(np.float64)[:, None]
    adjusted = (1.0 - float(alpha) * mask) * base + (
        float(alpha) * mask * cache
    )
    return adjusted / np.clip(adjusted.sum(axis=1, keepdims=True), 1e-8, None)


def select_finance_tda_cache(best: dict, data: dict, args) -> tuple[dict, np.ndarray, dict, np.ndarray]:
    state = {}
    train_x, state = build_tda_cache_matrix(data, "train", args, state)
    val_x, state = build_tda_cache_matrix(data, "val", args, state)
    test_x, state = build_tda_cache_matrix(data, "test", args, state)
    num_classes = len(TIMECAP_FINANCE_LABEL_NAMES)
    rows = []
    best_row = None
    best_nonbase_row = None
    best_val_prob = None
    base_val_prob = np.asarray(best["val_prob"], dtype=np.float64)
    base_val_pred = np.argmax(base_val_prob, axis=1)
    base_val_metrics = classification_metrics(data["y"]["val"], base_val_pred, base_val_prob)
    for k in parse_csv_ints(args.tda_cache_k_values):
        for temp in parse_csv_floats(args.tda_cache_temperature_values):
            val_cache_prob, val_cache_conf = finance_cache_probs(
                val_x,
                train_x,
                data["y"]["train"],
                num_classes,
                k,
                temp,
            )
            for alpha in parse_csv_floats(args.tda_cache_alpha_values):
                for threshold in parse_csv_floats(args.tda_cache_confidence_threshold_values):
                    for guard_mode in parse_csv_strings(args.tda_cache_guard_modes):
                        base_thresholds = (
                            (0.0,)
                            if guard_mode in ("none", "agreement")
                            else parse_csv_floats(args.tda_cache_base_confidence_threshold_values)
                        )
                        for base_threshold in base_thresholds:
                            val_prob = apply_finance_tda_cache(
                                best["val_prob"],
                                val_cache_prob,
                                val_cache_conf,
                                alpha,
                                threshold,
                                guard_mode,
                                base_threshold,
                            )
                            val_pred = np.argmax(val_prob, axis=1)
                            metrics = classification_metrics(data["y"]["val"], val_pred, val_prob)
                            cache_available = val_cache_conf >= float(threshold)
                            base_conf = np.asarray(best["val_prob"]).max(axis=1)
                            base_pred = np.argmax(best["val_prob"], axis=1)
                            cache_pred = np.argmax(val_cache_prob, axis=1)
                            if guard_mode == "none":
                                guard_available = np.ones_like(cache_available, dtype=bool)
                            elif guard_mode == "agreement":
                                guard_available = base_pred == cache_pred
                            elif guard_mode == "low_confidence":
                                guard_available = base_conf <= float(base_threshold)
                            elif guard_mode == "agreement_or_low_confidence":
                                guard_available = (base_pred == cache_pred) | (base_conf <= float(base_threshold))
                            else:
                                raise ValueError(f"Unknown finance TDA guard mode: {guard_mode}")
                            row = {
                                "k": int(k),
                                "alpha": float(alpha),
                                "temperature": float(temp),
                                "confidence_threshold": float(threshold),
                                "guard_mode": guard_mode,
                                "base_confidence_threshold": float(base_threshold),
                                "cache_coverage": float(cache_available.mean()),
                                "accepted_cache_coverage": float((cache_available & guard_available).mean()),
                                **metrics,
                            }
                            rows.append(row)
                            key = (metrics["f1_macro"], metrics["accuracy"], metrics.get("auroc", float("-inf")))
                            if best_row is None or key > best_row["selection_key"]:
                                best_row = {**row, "selection_key": key}
                                best_val_prob = val_prob
                            if float(alpha) > 0.0 and (
                                best_nonbase_row is None or key > best_nonbase_row["selection_key"]
                            ):
                                best_nonbase_row = {**row, "selection_key": key}
    if best_row is None:
        raise RuntimeError("No finance TDA cache candidate selected.")
    base_row = {
        "k": 0,
        "alpha": 0.0,
        "temperature": 0.0,
        "confidence_threshold": 0.0,
        "guard_mode": "none",
        "base_confidence_threshold": 0.0,
        "cache_coverage": 0.0,
        "accepted_cache_coverage": 0.0,
        **base_val_metrics,
    }
    best_nonbase_gain = (
        float(best_nonbase_row["f1_macro"]) - float(base_val_metrics["f1_macro"])
        if best_nonbase_row is not None
        else float("-inf")
    )
    selection_guard = {
        "mode": "min_val_f1_gain_over_base",
        "selection_min_delta": float(args.tda_cache_selection_min_delta),
        "base_val_f1_macro": float(base_val_metrics["f1_macro"]),
        "best_nonbase_val_f1_macro": (
            float(best_nonbase_row["f1_macro"]) if best_nonbase_row is not None else None
        ),
        "best_nonbase_val_gain": best_nonbase_gain,
        "selected_nonbase": bool(best_nonbase_gain >= float(args.tda_cache_selection_min_delta)),
    }
    if not selection_guard["selected_nonbase"]:
        best_row = {**base_row, "selection_key": (base_row["f1_macro"], base_row["accuracy"], base_row.get("auroc", float("-inf")))}
        best_val_prob = base_val_prob
    final_cache_splits = parse_csv_strings(args.tda_cache_final_cache_splits)
    if not final_cache_splits:
        final_cache_splits = ("train",)
    final_cache_x = np.concatenate(
        [train_x if split == "train" else val_x if split == "val" else build_tda_cache_matrix(data, split, args, state)[0] for split in final_cache_splits],
        axis=0,
    )
    final_cache_y = np.concatenate([data["y"][split] for split in final_cache_splits], axis=0)
    test_cache_prob, test_cache_conf = finance_cache_probs(
        test_x,
        final_cache_x,
        final_cache_y,
        num_classes,
        int(best_row["k"]),
        float(best_row["temperature"]),
    )
    test_prob = apply_finance_tda_cache(
        best["test_prob"],
        test_cache_prob,
        test_cache_conf,
        float(best_row["alpha"]),
        float(best_row["confidence_threshold"]),
        str(best_row.get("guard_mode", "none")),
        float(best_row.get("base_confidence_threshold", 0.0)),
    )
    test_metrics = classification_metrics(data["y"]["test"], np.argmax(test_prob, axis=1), test_prob)
    test_cache_available = test_cache_conf >= float(best_row["confidence_threshold"])
    test_base_conf = np.asarray(best["test_prob"]).max(axis=1)
    test_base_pred = np.argmax(best["test_prob"], axis=1)
    test_cache_pred = np.argmax(test_cache_prob, axis=1)
    test_guard_mode = str(best_row.get("guard_mode", "none"))
    test_base_threshold = float(best_row.get("base_confidence_threshold", 0.0))
    if test_guard_mode == "none":
        test_guard_available = np.ones_like(test_cache_available, dtype=bool)
    elif test_guard_mode == "agreement":
        test_guard_available = test_base_pred == test_cache_pred
    elif test_guard_mode == "low_confidence":
        test_guard_available = test_base_conf <= test_base_threshold
    elif test_guard_mode == "agreement_or_low_confidence":
        test_guard_available = (test_base_pred == test_cache_pred) | (test_base_conf <= test_base_threshold)
    else:
        raise ValueError(f"Unknown finance TDA guard mode: {test_guard_mode}")
    cache_info = {
        "enabled": True,
        "type": "posthoc_feature_space_tda_cache",
        "cache_split": "train",
        "final_cache_splits": list(final_cache_splits),
        "selection_split": "val",
        "embedding": "block_normalized_price_freq_evctx_plus_weighted_summary_tfidf",
        "text_weight": float(args.tda_cache_text_weight),
        "selection_guard": selection_guard,
        "selected": {key: value for key, value in best_row.items() if key != "selection_key"},
        "base_val_metrics": base_val_metrics,
        "val_grid": [{key: value for key, value in row.items()} for row in rows],
        "test_cache_coverage": float(test_cache_available.mean()),
        "test_accepted_cache_coverage": float((test_cache_available & test_guard_available).mean()),
        "validation_llm_usage": "none",
    }
    return cache_info, test_prob, test_metrics, best_val_prob


def uses_price(mode: str) -> bool:
    parts = set(mode.split("_"))
    return "price" in parts or mode == "combo"


def uses_freq(mode: str) -> bool:
    return "freq" in set(mode.split("_"))


def uses_event(mode: str) -> bool:
    return "event" in set(mode.split("_"))


def uses_event_context(mode: str) -> bool:
    return "evctx" in set(mode.split("_"))


def uses_text(mode: str) -> bool:
    return "text" in set(mode.split("_")) or mode == "combo"


def build_matrix(
    mode: str,
    price_features: np.ndarray,
    freq_features: np.ndarray,
    event_features: np.ndarray,
    event_context_features: np.ndarray,
    texts: np.ndarray,
    state: dict | None = None,
):
    state = {} if state is None else state
    if mode == "combo":
        mode = "price_text"

    dense_parts = []
    if uses_price(mode):
        scaler = state.get("price_scaler") or StandardScaler().fit(price_features)
        dense_parts.append(scaler.transform(price_features))
        state["price_scaler"] = scaler
    if uses_freq(mode):
        scaler = state.get("freq_scaler") or StandardScaler().fit(freq_features)
        dense_parts.append(scaler.transform(freq_features))
        state["freq_scaler"] = scaler
    if uses_event(mode):
        scaler = state.get("event_scaler") or StandardScaler().fit(event_features)
        dense_parts.append(scaler.transform(event_features))
        state["event_scaler"] = scaler
    if uses_event_context(mode):
        scaler = state.get("event_context_scaler") or StandardScaler().fit(event_context_features)
        dense_parts.append(scaler.transform(event_context_features))
        state["event_context_scaler"] = scaler
    dense = np.concatenate(dense_parts, axis=1) if dense_parts else None

    if uses_text(mode):
        vectorizer = state.get("vectorizer")
        if vectorizer is None:
            raise RuntimeError("text vectorizer must be fitted outside build_matrix")
        text_matrix = vectorizer.transform(texts)
        if dense is None:
            return text_matrix, state
        return sparse.hstack([sparse.csr_matrix(dense), text_matrix]), state

    if dense is not None:
        return dense, state

    # Backwards-compatible explicit cases are covered above; this path catches typos.
    if mode == "price":
        scaler = state.get("price_scaler") or StandardScaler().fit(price_features)
        return scaler.transform(price_features), {"price_scaler": scaler}
    if mode == "text":
        vectorizer = state.get("vectorizer")
        if vectorizer is None:
            raise RuntimeError("text vectorizer must be fitted outside build_matrix")
        return vectorizer.transform(texts), {"vectorizer": vectorizer}
    raise ValueError(f"Unsupported modality: {mode}")


def fit_candidate(mode: str, c_value: float, class_weight, data: dict, args):
    state = {}
    if uses_text(mode):
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=args.min_text_df,
            max_features=args.max_text_features,
            stop_words="english",
        ).fit(data["text"]["train"])
        state["vectorizer"] = vectorizer
    if uses_price(mode):
        state["price_scaler"] = StandardScaler().fit(data["price"]["train"])
    if uses_freq(mode):
        state["freq_scaler"] = StandardScaler().fit(data["freq"]["train"])
    if uses_event(mode):
        state["event_scaler"] = StandardScaler().fit(data["event"]["train"])
    if uses_event_context(mode):
        state["event_context_scaler"] = StandardScaler().fit(data["event_context"]["train"])

    x_train, state = build_matrix(
        mode,
        data["price"]["train"],
        data["freq"]["train"],
        data["event"]["train"],
        data["event_context"]["train"],
        data["text"]["train"],
        state,
    )
    x_val, _ = build_matrix(
        mode,
        data["price"]["val"],
        data["freq"]["val"],
        data["event"]["val"],
        data["event_context"]["val"],
        data["text"]["val"],
        state,
    )
    x_test, _ = build_matrix(
        mode,
        data["price"]["test"],
        data["freq"]["test"],
        data["event"]["test"],
        data["event_context"]["test"],
        data["text"]["test"],
        state,
    )

    clf = LogisticRegression(
        C=c_value,
        class_weight=class_weight,
        max_iter=5000,
        random_state=args.seed,
    )
    clf.fit(x_train, data["y"]["train"])

    val_prob = expand_proba(clf, clf.predict_proba(x_val))
    test_prob = expand_proba(clf, clf.predict_proba(x_test))
    best_bias_strength = None
    best_bias = np.ones((val_prob.shape[1],), dtype=np.float64)
    best_val_prob = val_prob
    best_val_pred = np.argmax(val_prob, axis=1)
    best_val_metrics = classification_metrics(data["y"]["val"], best_val_pred, best_val_prob)
    for strength in args.calibration_grid_values:
        bias = class_prior_bias(data["y"]["train"], data["y"]["val"], strength, num_classes=val_prob.shape[1])
        adjusted_val_prob = apply_probability_bias(val_prob, bias)
        adjusted_val_pred = np.argmax(adjusted_val_prob, axis=1)
        adjusted_val_metrics = classification_metrics(data["y"]["val"], adjusted_val_pred, adjusted_val_prob)
        key = (adjusted_val_metrics["f1_macro"], adjusted_val_metrics["accuracy"])
        best_key = (best_val_metrics["f1_macro"], best_val_metrics["accuracy"])
        if key > best_key:
            best_bias_strength = strength
            best_bias = bias
            best_val_prob = adjusted_val_prob
            best_val_pred = adjusted_val_pred
            best_val_metrics = adjusted_val_metrics

    test_prob = apply_probability_bias(test_prob, best_bias)
    test_pred = np.argmax(test_prob, axis=1)
    return {
        "mode": mode,
        "c": c_value,
        "class_weight": class_weight if isinstance(class_weight, str) else None,
        "calibration_strength": best_bias_strength,
        "class_bias": [float(value) for value in best_bias],
        "model": clf,
        "state": state,
        "val_metrics": best_val_metrics,
        "val_pred": best_val_pred,
        "val_prob": best_val_prob,
        "test_metrics": classification_metrics(data["y"]["test"], test_pred, test_prob),
        "test_pred": test_pred,
        "test_prob": test_prob,
    }


def fit_expert_candidates(
    mode: str,
    c_grid: tuple[float, ...],
    data: dict,
    args,
) -> list[dict]:
    candidates = []
    class_weights = ["balanced"]
    if args.include_plain:
        class_weights.append(None)
    for c_value in c_grid:
        for class_weight in class_weights:
            candidates.append(fit_candidate(mode, c_value, class_weight, data, args))
    return candidates


def select_expert(candidates: list[dict], args, prior: np.ndarray) -> dict:
    annotate_selection(candidates, args, prior)
    return max(candidates, key=lambda cand: tuple(cand["selection_score"]))


def fit_expert_gate_candidate(
    data: dict,
    args,
    market_c_grid: tuple[float, ...],
    context_c_grid: tuple[float, ...],
    gate_values: tuple[float, ...],
) -> dict:
    prior = train_prior(data["y"]["train"], num_classes=len(TIMECAP_FINANCE_LABEL_NAMES))
    market_candidates = fit_expert_candidates(args.expert_market_mode, market_c_grid, data, args)
    context_candidates = fit_expert_candidates(args.expert_context_mode, context_c_grid, data, args)
    market = select_expert(market_candidates, args, prior)
    context = select_expert(context_candidates, args, prior)

    best_val = None
    best_config = None
    best_val_prob = None
    best_val_pred = None
    for context_weight in gate_values:
        mixture = (
            (1.0 - float(context_weight)) * np.asarray(market["val_prob"], dtype=np.float64)
            + float(context_weight) * np.asarray(context["val_prob"], dtype=np.float64)
        )
        mixture = mixture / mixture.sum(axis=1, keepdims=True).clip(min=1e-8)
        pred = np.argmax(mixture, axis=1)
        metrics = classification_metrics(data["y"]["val"], pred, mixture)
        key = (metrics["f1_macro"], metrics["accuracy"], metrics.get("auroc", float("-inf")))
        if best_val is None or key > best_val:
            best_val = key
            best_config = {
                "context_weight": float(context_weight),
                "market_weight": float(1.0 - float(context_weight)),
            }
            best_val_prob = mixture
            best_val_pred = pred

    val_metrics = classification_metrics(data["y"]["val"], best_val_pred, best_val_prob)
    raw_delta = float(val_metrics["f1_macro"] - context["val_metrics"]["f1_macro"])
    min_delta = float(args.expert_gate_min_context_delta)
    if raw_delta < min_delta:
        raw_config = dict(best_config)
        best_config = {
            "context_weight": 1.0,
            "market_weight": 0.0,
            "fallback_to_context": True,
            "min_context_delta": min_delta,
            "raw_val_delta_over_context": raw_delta,
            "raw_selected_gate": raw_config,
        }
        val_metrics = context["val_metrics"]
        val_prob = context["val_prob"]
        val_pred = context["val_pred"]
        test_metrics = context["test_metrics"]
        test_prob = context["test_prob"]
        test_pred = context["test_pred"]
    else:
        best_config["fallback_to_context"] = False
        best_config["min_context_delta"] = min_delta
        best_config["raw_val_delta_over_context"] = raw_delta
        context_weight = float(best_config["context_weight"])
        test_prob = (
            (1.0 - context_weight) * np.asarray(market["test_prob"], dtype=np.float64)
            + context_weight * np.asarray(context["test_prob"], dtype=np.float64)
        )
        test_prob = test_prob / test_prob.sum(axis=1, keepdims=True).clip(min=1e-8)
        test_pred = np.argmax(test_prob, axis=1)
        test_metrics = classification_metrics(data["y"]["test"], test_pred, test_prob)
        val_prob = best_val_prob
        val_pred = best_val_pred
    return {
        "mode": "expert_gate",
        "c": None,
        "class_weight": None,
        "calibration_strength": None,
        "class_bias": None,
        "model": None,
        "state": {
            "market": market["state"],
            "context": context["state"],
        },
        "experts": {
            "market": market,
            "context": context,
        },
        "expert_gate": best_config,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_pred": val_pred,
        "val_prob": val_prob,
        "test_pred": test_pred,
        "test_prob": test_prob,
        "selection_score": [float(val_metrics["f1_macro"]), float(val_metrics["accuracy"]), 0.0],
        "expert_candidates": {
            "market": market_candidates,
            "context": context_candidates,
        },
    }


def prediction_distribution(counts: dict[str, int], num_classes: int = 3) -> np.ndarray:
    total = float(sum(int(counts.get(str(idx), 0)) for idx in range(num_classes)))
    if total <= 0:
        return np.full((num_classes,), 1.0 / num_classes, dtype=np.float64)
    return np.asarray([int(counts.get(str(idx), 0)) / total for idx in range(num_classes)], dtype=np.float64)


def train_prior(labels: np.ndarray, num_classes: int = 3) -> np.ndarray:
    counts = np.bincount(labels.astype(int), minlength=num_classes).astype(np.float64) + 1.0
    return counts / counts.sum()


def candidate_selection_score(candidate: dict, args, prior: np.ndarray | None = None) -> tuple[float, float, float]:
    val_metrics = candidate["val_metrics"]
    if args.selection_strategy == "val_auc":
        return (
            float(val_metrics.get("auroc", float("-inf"))),
            float(val_metrics["f1_macro"]),
            float(val_metrics["accuracy"]),
        )
    if args.selection_strategy == "val_f1_prior_penalty":
        if prior is None:
            raise ValueError("prior is required for val_f1_prior_penalty")
        pred_dist = prediction_distribution(val_metrics["pred_counts"], num_classes=len(prior))
        prior_penalty = float(np.abs(pred_dist - prior).sum())
        score = float(val_metrics["f1_macro"]) - float(args.prior_penalty_strength) * prior_penalty
        return (score, float(val_metrics["f1_macro"]), float(val_metrics["accuracy"]))
    # Macro-F1 is primary. Accuracy is a gentle tie-breaker for near-identical F1.
    return (float(val_metrics["f1_macro"]), float(val_metrics["accuracy"]), 0.0)


def annotate_selection(candidates: list[dict], args, prior: np.ndarray | None = None) -> None:
    for candidate in candidates:
        candidate["selection_score"] = list(candidate_selection_score(candidate, args, prior))
        if args.selection_strategy == "val_f1_prior_penalty" and prior is not None:
            pred_dist = prediction_distribution(candidate["val_metrics"]["pred_counts"], num_classes=len(prior))
            candidate["val_prediction_prior_l1"] = float(np.abs(pred_dist - prior).sum())


def main() -> int:
    args = parse_args()
    modalities = tuple(item.strip() for item in args.modalities.split(",") if item.strip())
    valid_modalities = {
        "price",
        "freq",
        "event",
        "price_freq",
        "price_event",
        "freq_event",
        "price_freq_event",
        "evctx",
        "price_evctx",
        "freq_evctx",
        "price_freq_evctx",
        "text",
        "price_text",
        "freq_text",
        "event_text",
        "evctx_text",
        "price_freq_text",
        "price_event_text",
        "price_evctx_text",
        "freq_event_text",
        "freq_evctx_text",
        "price_freq_event_text",
        "price_freq_evctx_text",
        "combo",
        "expert_gate",
    }
    invalid = sorted(set(modalities) - valid_modalities)
    if invalid:
        raise ValueError(f"Unsupported modalities: {invalid}")
    expert_gate_modes = {"expert_gate"}
    special_modes = expert_gate_modes
    expert_base_modes = valid_modalities - special_modes
    invalid_expert_modes = sorted(
        mode
        for mode in (args.expert_market_mode, args.expert_context_mode)
        if mode not in expert_base_modes
    )
    if invalid_expert_modes:
        raise ValueError(f"Unsupported expert base modes: {invalid_expert_modes}")
    c_grid = tuple(float(item) for item in args.c_grid.split(",") if item.strip())
    args.calibration_grid_values = tuple(
        float(item) for item in args.calibration_grid.split(",") if item.strip()
    )
    if not args.calibration_grid_values:
        raise ValueError("--calibration_grid must contain at least one value.")

    root, indices, windows, labels = load_finance_arrays(args.timecap_dataset, args.timecap_data_root)
    positions = split_positions(len(labels))
    price_all = engineer_price_features(windows, TARGET_COL[args.timecap_dataset])
    freq_all = engineer_frequency_features(windows, TARGET_COL[args.timecap_dataset])
    text_all = load_summaries(root, np.arange(len(labels)))
    needs_expert_gate = any(mode in expert_gate_modes for mode in modalities)
    base_modes_for_feature_loading = set(modalities)
    needs_event = needs_expert_gate or any(
        uses_event(mode) or uses_event_context(mode) for mode in base_modes_for_feature_loading
    )
    if needs_event:
        event_all, event_feature_names, event_info = load_event_features(
            args.event_token_path,
            args.timecap_dataset,
            np.arange(len(labels)),
        )
    else:
        event_all = np.zeros((len(labels), 0), dtype=np.float32)
        event_feature_names = tuple()
        event_info = {"path": str(Path(args.event_token_path)), "feature_dim": 0, "feature_names": []}
    if needs_expert_gate or any(uses_event_context(mode) for mode in base_modes_for_feature_loading):
        event_context_all, event_context_feature_names = engineer_event_context_features(
            windows,
            TARGET_COL[args.timecap_dataset],
            event_all,
            event_feature_names,
        )
    else:
        event_context_all = np.zeros((len(labels), 0), dtype=np.float32)
        event_context_feature_names = tuple()
    data = {
        "price": {split: price_all[idx] for split, idx in positions.items()},
        "freq": {split: freq_all[idx] for split, idx in positions.items()},
        "event": {split: event_all[idx] for split, idx in positions.items()},
        "event_context": {split: event_context_all[idx] for split, idx in positions.items()},
        "text": {split: text_all[idx] for split, idx in positions.items()},
        "y": {split: labels[idx] for split, idx in positions.items()},
    }

    prior = train_prior(data["y"]["train"], num_classes=len(TIMECAP_FINANCE_LABEL_NAMES))
    candidates = []
    market_c_grid = tuple(
        float(item)
        for item in (args.expert_market_c_grid or args.c_grid).split(",")
        if item.strip()
    )
    context_c_grid = tuple(
        float(item)
        for item in (args.expert_context_c_grid or args.c_grid).split(",")
        if item.strip()
    )
    gate_values = tuple(float(item) for item in args.expert_gate_grid.split(",") if item.strip())
    expert_gate_candidate = None
    if any(mode in expert_gate_modes for mode in modalities):
        expert_gate_candidate = fit_expert_gate_candidate(
            data,
            args,
            market_c_grid,
            context_c_grid,
            gate_values,
        )
        candidates.append(expert_gate_candidate)
    class_weights = ["balanced"]
    if args.include_plain:
        class_weights.append(None)
    for mode in modalities:
        if mode in special_modes:
            continue
        for c_value in c_grid:
            for class_weight in class_weights:
                candidates.append(fit_candidate(mode, c_value, class_weight, data, args))
    annotate_selection(candidates, args, prior)
    best = max(candidates, key=lambda cand: tuple(cand["selection_score"]))
    run_name = args.run_name or (
        f"{args.timecap_dataset}_finance_logreg_{best['mode']}_"
        f"{best['class_weight'] or 'plain'}_C{best['c']}_seed{args.seed}"
    )
    run_dir = Path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "model.pkl").open("wb") as handle:
        pickle.dump(
            {
                "model": best["model"],
                "state": best["state"],
                "mode": best["mode"],
                "experts": best.get("experts"),
                "expert_gate": best.get("expert_gate"),
                "target_col": TARGET_COL[args.timecap_dataset],
                "price_feature_names": TIMECAP_FINANCE_FEATURES,
                "frequency_modality": "rfft_spectral_features",
                "event_token_path": str(Path(args.event_token_path)),
                "event_feature_names": event_feature_names,
                "event_context_feature_names": event_context_feature_names,
                "calibration_strength": best["calibration_strength"],
                "class_bias": best["class_bias"],
                "class_names": TIMECAP_FINANCE_LABEL_NAMES,
            },
            handle,
        )

    test_idx = positions["test"]
    raw_base_test_prob = np.asarray(best["test_prob"], dtype=np.float64)
    raw_base_test_pred = np.asarray(best["test_pred"], dtype=np.int64)
    raw_base_test_metrics = dict(best["test_metrics"])
    tda_cache = {"enabled": False, "reason": "disabled"}
    if args.enable_tda_cache:
        tda_cache, base_test_prob, base_test_metrics, _best_val_prob_after_tda = select_finance_tda_cache(best, data, args)
        base_test_pred = np.argmax(base_test_prob, axis=1)
    else:
        base_test_prob = raw_base_test_prob
        base_test_pred = raw_base_test_pred
        base_test_metrics = raw_base_test_metrics
    test_time_incontext = {
        "enabled": bool(args.enable_test_time_incontext_tta),
        "protocol": "test_time",
        "protocol_scope": "main",
        "split": "test",
        "llm_usage": (
            "offline in-context predictions are loaded after validation-selected model selection "
            "and applied to the test split only"
            if args.enable_test_time_incontext_tta
            else "none"
        ),
    }
    final_test_prob = base_test_prob
    final_test_pred = base_test_pred
    final_test_metrics = base_test_metrics
    test_incontext_prob = None
    test_incontext_available = None
    test_incontext_accepted = None
    test_base_confidence = None
    test_incontext_pred = None
    test_incontext_guard_reasons: list[str] = []
    if args.enable_test_time_incontext_tta:
        prediction_dir = args.test_time_incontext_prediction_dir or (root / "gpt_predict_in-context")
        test_incontext_prob, test_incontext_available, test_incontext_info = load_test_time_incontext_probs(
            prediction_dir,
            args.timecap_dataset,
            test_idx,
            args.test_time_incontext_k,
            args.test_time_incontext_label_confidence,
        )
        (
            test_incontext_accepted,
            test_base_confidence,
            test_incontext_pred,
            test_incontext_guard_reasons,
        ) = test_time_incontext_acceptance(
            base_test_prob,
            test_incontext_prob,
            test_incontext_available,
            args.test_time_incontext_guard_mode,
            args.test_time_incontext_base_confidence_threshold,
        )
        final_test_prob = apply_test_time_incontext_tta(
            base_test_prob,
            test_incontext_prob,
            test_incontext_available,
            args.test_time_incontext_weight,
            test_incontext_accepted,
        )
        final_test_pred = np.argmax(final_test_prob, axis=1)
        final_test_metrics = classification_metrics(data["y"]["test"], final_test_pred, final_test_prob)
        accepted_count = int(test_incontext_accepted.sum())
        available_count = int(test_incontext_available.sum())
        test_time_incontext.update(
            {
                "prediction_dir": str(prediction_dir),
                "incontext_k": int(args.test_time_incontext_k),
                "label_confidence": float(args.test_time_incontext_label_confidence),
                "fixed_weight": float(args.test_time_incontext_weight),
                "guard": {
                    "mode": args.test_time_incontext_guard_mode,
                    "base_confidence_threshold": float(args.test_time_incontext_base_confidence_threshold),
                    "accepted_count": accepted_count,
                    "available_count": available_count,
                    "total_count": int(len(test_incontext_available)),
                    "accepted_coverage": float(test_incontext_accepted.mean())
                    if len(test_incontext_accepted)
                    else 0.0,
                    "accepted_given_available": float(accepted_count / available_count)
                    if available_count
                    else 0.0,
                    "raw_coverage": float(test_incontext_available.mean())
                    if len(test_incontext_available)
                    else 0.0,
                },
                "coverage": test_incontext_info,
                "base_test_metrics_before_incontext_tta": base_test_metrics,
            }
        )
    rows = []
    for row_idx, pos in enumerate(test_idx):
        pred = int(final_test_pred[row_idx])
        row = {
            "sample_id": f"{args.timecap_dataset}_{int(indices[pos])}",
            "position": int(pos),
            "y_true": int(labels[pos]),
            "y_pred": pred,
            "label": TIMECAP_FINANCE_LABEL_NAMES[int(labels[pos])],
            "prediction": TIMECAP_FINANCE_LABEL_NAMES[pred],
            "prob": [float(value) for value in final_test_prob[row_idx]],
            "base_y_pred_before_test_time_tta": int(base_test_pred[row_idx]),
            "base_prob_before_test_time_tta": [float(value) for value in base_test_prob[row_idx]],
        }
        if args.enable_test_time_incontext_tta:
            is_available = bool(test_incontext_available[row_idx])
            llm_prob = test_incontext_prob[row_idx]
            llm_label = int(test_incontext_pred[row_idx]) if is_available else None
            is_accepted = bool(test_incontext_accepted[row_idx])
            row.update(
                {
                    "test_time_incontext_available": is_available,
                    "test_time_incontext_accepted": is_accepted,
                    "test_time_incontext_guard_reason": test_incontext_guard_reasons[row_idx],
                    "base_confidence_before_test_time_tta": float(test_base_confidence[row_idx]),
                    "test_time_incontext_prob": [float(value) for value in llm_prob] if is_available else None,
                    "test_time_incontext_label": TIMECAP_FINANCE_LABEL_NAMES[llm_label]
                    if llm_label is not None
                    else None,
                }
            )
        rows.append(row)
    write_jsonl(run_dir / "predictions.jsonl", rows)

    summary = {
        "dataset": args.timecap_dataset,
        "method": "timecap_finance_feature_logreg",
        "protocol_scope": "main",
        "unified_tta_ttt_protocol": {
            "version": "test_time_incontext_tta_v2",
            "protocol_scope": "main",
            "base_stage": (
                "validation-selected deterministic finance evidence head over fixed "
                "TimeCAP finance price windows and GPT summaries"
            ),
            "tda_stage": (
                "validation-selected non-LLM feature-space TDA/cache is applied after "
                "the deterministic finance evidence-context head"
                if args.enable_tda_cache
                else "disabled"
            ),
            "event_context_stage": (
                "deterministic event-price evidence is available to train/val/test as a normal "
                "feature, not as in-context supervision"
            ),
            "incontext_stage": (
                "offline in-context predictions are fused on the test split only through a fixed "
                "unsupervised guard"
                if args.enable_test_time_incontext_tta
                else "disabled"
            ),
            "ttt_stage": "none in this run; no gradient update is applied at test time",
            "llm_training_usage": "none",
            "validation_llm_usage": "none",
            "incontext_split": "test" if args.enable_test_time_incontext_tta else None,
        },
        "run_dir": str(run_dir),
        "seed": args.seed,
        "data_source": {
            "type": "timecap_finance",
            "data_root": str(Path(args.timecap_data_root)),
            "summary_root": str(root / "gpt_summary"),
            "event_token_path": str(Path(args.event_token_path)),
        },
        "class_names": list(TIMECAP_FINANCE_LABEL_NAMES),
        "sizes": {split: int(len(idx)) for split, idx in positions.items()},
        "price_features": list(TIMECAP_FINANCE_FEATURES),
        "engineered_price_dim": int(price_all.shape[1]),
        "engineered_frequency_dim": int(freq_all.shape[1]),
        "engineered_event_dim": int(event_all.shape[1]),
        "engineered_event_context_dim": int(event_context_all.shape[1]),
        "event_tokens": event_info,
        "active_modalities": list(modalities),
        "frequency_modality": {
            "name": "rfft_spectral_features",
            "source": "20-day log-return and relative-level windows",
            "features": [
                "log spectral magnitudes",
                "low/mid/high band energy ratios",
                "spectral centroid",
                "spectral entropy",
                "dominant frequency bin",
                "dominant frequency energy share",
                "target-index spectrum",
            ],
        },
        "event_modality": {
            "name": (
                "controlled_summary_event_tokens"
                if "controlled" in str(event_info.get("manifest", {}).get("schema_version", "")).lower()
                else "rule_based_summary_event_tokens"
            ),
            "source": "TimeCAP finance GPT summaries",
            "feature_names": list(event_feature_names),
            "llm_usage": "none",
        },
        "event_context_modality": {
            "name": "deterministic_event_context_adapter",
            "source": (
                "Finance event support crossed with target-index momentum and VIX/risk regime. "
                "This is a deterministic evidence feature available to train/val/test over fixed "
                "TimeCAP finance inputs, not an in-context or LLM training signal."
            ),
            "feature_names": list(event_context_feature_names),
            "llm_usage": "none",
        },
        "evidence_context_adapter": {
            "enabled": True,
            "type": "deterministic_finance_event_context_head",
            "feature_dim": int(event_context_all.shape[1]),
            "feature_names": list(event_context_feature_names),
            "llm_usage": "none",
        },
        "tda_cache": tda_cache,
        "selection_metric": args.selection_strategy,
        "selection": {
            "strategy": args.selection_strategy,
            "prior_penalty_strength": float(args.prior_penalty_strength),
            "train_prior": [float(value) for value in prior],
            "incontext_usage": "none; in-context TTA is applied only after validation model selection",
            "score_fields": (
                ["val_f1_minus_prior_l1_penalty", "val_f1_macro", "val_accuracy"]
                if args.selection_strategy == "val_f1_prior_penalty"
                else ["val_auroc", "val_f1_macro", "val_accuracy"]
                if args.selection_strategy == "val_auc"
                else ["val_f1_macro", "val_accuracy", "tie_breaker"]
            ),
        },
        "expert_gate_search": {
            "market_expert": args.expert_market_mode,
            "context_expert": args.expert_context_mode,
            "market_c_grid": (
                [float(item) for item in (args.expert_market_c_grid or args.c_grid).split(",") if item.strip()]
                if needs_expert_gate
                else None
            ),
            "context_c_grid": (
                [float(item) for item in (args.expert_context_c_grid or args.c_grid).split(",") if item.strip()]
                if needs_expert_gate
                else None
            ),
            "context_weight_grid": (
                [float(item) for item in args.expert_gate_grid.split(",") if item.strip()]
                if needs_expert_gate
                else None
            ),
            "min_context_delta": (
                float(args.expert_gate_min_context_delta)
                if needs_expert_gate
                else None
            ),
        },
        "test_time_incontext_tta": test_time_incontext,
        "base_test_metrics_before_evidence_context": raw_base_test_metrics,
        "test_metrics_before_tda_cache": raw_base_test_metrics,
        "test_tda_metrics_before_incontext_tta": base_test_metrics,
        "base_test_metrics_before_incontext_tta": base_test_metrics,
        "calibration_grid": list(args.calibration_grid_values),
        "calibration": {
            "name": "validation_selected_class_prior_bias",
            "description": (
                "Optional post-fit class-bias applied to validation/test probabilities. "
                "The strength is selected on validation macro-F1 only."
            ),
        },
        "pruned_default_architectures": [
            "neural classifier head",
            "frequency token inside the Transformer",
            "frequency branch inside the Transformer",
            "phase tokenization",
            "retrieval memory",
            "summary TF-IDF",
            "price+summary combo",
        ],
        "ablation_note": (
            "The default finance path now treats frequency-domain information as "
            "an explicit modality rather than a Transformer token/branch. Text "
            "modes remain available through --modalities for explicit ablations."
        ),
        "best": {
            "mode": best["mode"],
            "c": best["c"],
            "class_weight": best["class_weight"],
            "calibration_strength": best["calibration_strength"],
            "class_bias": best["class_bias"],
            "expert_gate": best.get("expert_gate"),
        },
        "val_metrics": best["val_metrics"],
        "base_test_metrics_before_test_time_tta": base_test_metrics,
        "base_test_metrics_before_incontext_tta": base_test_metrics,
        "test_metrics": final_test_metrics,
        "candidates": [
            {
                "mode": cand["mode"],
                "c": cand["c"],
                "class_weight": cand["class_weight"],
                "calibration_strength": cand["calibration_strength"],
                "class_bias": cand["class_bias"],
                "expert_gate": cand.get("expert_gate"),
                "selection_score": cand["selection_score"],
                "val_prediction_prior_l1": cand.get("val_prediction_prior_l1"),
                "val_metrics": cand["val_metrics"],
                "test_metrics": cand["test_metrics"],
            }
            for cand in candidates
        ],
    }
    write_json(run_dir / "summary.json", summary)
    print(
        json.dumps(
            {
                "saved": str(run_dir / "summary.json"),
                "best": summary["best"],
                "test_time_incontext_tta": summary["test_time_incontext_tta"],
                "base_test_metrics_before_test_time_tta": summary["base_test_metrics_before_test_time_tta"],
                "test_metrics": summary["test_metrics"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
