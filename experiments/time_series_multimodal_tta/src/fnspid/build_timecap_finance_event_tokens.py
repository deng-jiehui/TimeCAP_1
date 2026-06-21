from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

try:
    from .common import REPO_ROOT, compact_text, write_json, write_jsonl
except ImportError:
    from common import REPO_ROOT, compact_text, write_json, write_jsonl


DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "timecap"
    / "finance_rule_event_tokens.npz"
)
SCHEMA_VERSION = "timecap_finance_rule_event_tokens_v1"
TIMECAP_FINANCE_DATASETS = ("finance_sp500", "finance_nikkei")
TARGET_ALIASES = {
    "finance_sp500": ("s&p 500", "sp500", "s&p"),
    "finance_nikkei": ("nikkei 225", "nikkei"),
}

EVENT_PATTERNS = {
    "market_trend": (
        r"\btrend(?:ed|ing)?\b",
        r"\bupward\b",
        r"\bdowntrend\b",
        r"\brebound(?:ed|ing)?\b",
        r"\brecover(?:ed|y|ies|ing)?\b",
        r"\bincrease(?:d|s|ing)?\b",
        r"\bdecrease(?:d|s|ing)?\b",
        r"\bdeclin(?:e|ed|es|ing)\b",
    ),
    "volatility_risk": (
        r"\bvix\b",
        r"\bfear index\b",
        r"\bvolatil(?:e|ity)\b",
        r"\bfluctuat(?:e|ed|es|ing|ions?)\b",
        r"\buncertain(?:ty)?\b",
        r"\bturbulence\b",
        r"\bdisruption(?:s)?\b",
    ),
    "global_equity": (
        r"\bnikkei(?: 225)?\b",
        r"\bftse(?: 100)?\b",
        r"\binternational\b",
        r"\bglobal market(?:s)?\b",
        r"\basian\b",
        r"\beuropean\b",
    ),
    "safe_haven_gold": (
        r"\bgold\b",
        r"\bsafe[- ]haven\b",
        r"\bflight to safety\b",
    ),
    "energy_oil": (
        r"\bcrude oil\b",
        r"\boil\b",
        r"\benergy\b",
        r"\bdemand\b",
        r"\bsupply\b",
    ),
    "fx_currency": (
        r"\beur/usd\b",
        r"\busd/jpy\b",
        r"\busd/cny\b",
        r"\bcurrency\b",
        r"\bdollar\b",
        r"\byen\b",
        r"\byuan\b",
        r"\bexchange rate(?:s)?\b",
    ),
    "macro_policy": (
        r"\binflation\b",
        r"\bcentral bank(?:s)?\b",
        r"\beconomic\b",
        r"\bgrowth\b",
        r"\btrade\b",
        r"\binvestment\b",
        r"\bpolicy\b",
    ),
}

POSITIVE_PATTERNS = (
    r"\bupward\b",
    r"\btrended higher\b",
    r"\btrended upwards\b",
    r"\bincrease(?:d|s|ing)?\b",
    r"\brose\b",
    r"\brebound(?:ed|ing)?\b",
    r"\brecover(?:ed|y|ies|ing)?\b",
    r"\bpositive sentiment\b",
    r"\binvestor confidence\b",
    r"\bresilien(?:t|ce)\b",
    r"\bstrong(?:er|ly|thening)?\b",
    r"\blow and stable\b",
    r"\brelatively low\b",
)
NEGATIVE_PATTERNS = (
    r"\bdowntrend\b",
    r"\bdownward\b",
    r"\bdeclin(?:e|ed|es|ing)\b",
    r"\bdecrease(?:d|s|ing)?\b",
    r"\bfell\b",
    r"\bbearish\b",
    r"\bweak(?:er|ening|ness)?\b",
    r"\bconcern(?:s)?\b",
    r"\buncertain(?:ty)?\b",
    r"\bturbulence\b",
    r"\bdisruption(?:s)?\b",
    r"\belevated\b",
    r"\bflight to safety\b",
    r"\bdemand concern(?:s)?\b",
)
UP_HINT_PATTERNS = POSITIVE_PATTERNS + (
    r"\bgrowing\b",
    r"\brising demand\b",
)
DOWN_HINT_PATTERNS = NEGATIVE_PATTERNS + (
    r"\brisk aversion\b",
    r"\bmarket instability\b",
)
LOW_VOL_PATTERNS = (
    r"\blow and stable\b",
    r"\brelatively low\b",
    r"\bnot expecting significant market turbulence\b",
    r"\bnot anticipating significant market disruptions\b",
)
HIGH_VOL_PATTERNS = (
    r"\belevated\b",
    r"\bhigher uncertainty\b",
    r"\bmarket turbulence\b",
    r"\bmarket disruptions\b",
    r"\bmarket instability\b",
)
SAFE_HAVEN_PATTERNS = (r"\bsafe[- ]haven\b", r"\bflight to safety\b")
OIL_DEMAND_CONCERN_PATTERNS = (
    r"\boil.*demand concern(?:s)?\b",
    r"\bdemand concern(?:s)?.*oil\b",
    r"\bglobal demand\b",
)
FX_STRESS_PATTERNS = (
    r"\bweakening\b",
    r"\bdepreciation\b",
    r"\bstrengthening against\b",
    r"\bcurrency market adjustment(?:s)?\b",
)

EVENT_FEATURE_NAMES = (
    "summary_chars",
    "sentence_count",
    "market_trend_count",
    "volatility_risk_count",
    "global_equity_count",
    "safe_haven_gold_count",
    "energy_oil_count",
    "fx_currency_count",
    "macro_policy_count",
    "positive_count",
    "negative_count",
    "uncertainty_count",
    "up_hint_count",
    "down_hint_count",
    "low_volatility_count",
    "high_volatility_count",
    "safe_haven_count",
    "oil_demand_concern_count",
    "fx_stress_count",
    "target_sentence_count",
    "target_positive_count",
    "target_negative_count",
    "target_up_hint_count",
    "target_down_hint_count",
    "target_volatility_count",
    "target_trend_count",
    "net_polarity",
    "target_net_polarity",
    "direction_margin",
    "target_direction_margin",
    "event_density",
    "target_event_density",
    "has_low_volatility",
    "has_high_volatility",
    "has_safe_haven",
    "has_oil_demand_concern",
    "has_fx_stress",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build transparent rule-based event-token features from TimeCAP finance "
            "GPT summaries. No LLM calls are made; the output is an auditable .npz "
            "feature bank plus a JSONL token audit."
        )
    )
    parser.add_argument("--data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--datasets",
        default=",".join(TIMECAP_FINANCE_DATASETS),
        help="Comma-separated TimeCAP finance dataset ids.",
    )
    parser.add_argument("--max_text_chars", type=int, default=4000)
    parser.add_argument("--limit", type=int, default=None, help="Optional first-N summaries for smoke tests.")
    return parser.parse_args()


def parse_datasets(value: str) -> list[str]:
    datasets = [part.strip() for part in value.split(",") if part.strip()]
    invalid = [name for name in datasets if name not in TIMECAP_FINANCE_DATASETS]
    if invalid:
        raise ValueError(f"Unsupported TimeCAP finance dataset(s): {invalid}")
    if not datasets:
        raise ValueError("--datasets must contain at least one dataset.")
    return datasets


def split_sentences(text: str) -> list[str]:
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text or "") if part.strip()]
    return sentences or ([text.strip()] if text.strip() else [])


def count_patterns(text: str, patterns: tuple[str, ...]) -> int:
    lower = (text or "").lower()
    return int(sum(len(re.findall(pattern, lower)) for pattern in patterns))


def contains_alias(sentence: str, aliases: tuple[str, ...]) -> bool:
    lower = sentence.lower()
    return any(alias in lower for alias in aliases)


def vectorize_summary(text: str, dataset: str) -> tuple[np.ndarray, dict]:
    text = compact_text(text, max_chars=10_000)
    sentences = split_sentences(text)
    aliases = TARGET_ALIASES[dataset]
    target_sentences = [sentence for sentence in sentences if contains_alias(sentence, aliases)]
    target_text = " ".join(target_sentences)

    category_counts = {
        name: count_patterns(text, patterns) for name, patterns in EVENT_PATTERNS.items()
    }
    target_category_counts = {
        name: count_patterns(target_text, patterns) for name, patterns in EVENT_PATTERNS.items()
    }
    positive = count_patterns(text, POSITIVE_PATTERNS)
    negative = count_patterns(text, NEGATIVE_PATTERNS)
    up_hint = count_patterns(text, UP_HINT_PATTERNS)
    down_hint = count_patterns(text, DOWN_HINT_PATTERNS)
    target_positive = count_patterns(target_text, POSITIVE_PATTERNS)
    target_negative = count_patterns(target_text, NEGATIVE_PATTERNS)
    target_up_hint = count_patterns(target_text, UP_HINT_PATTERNS)
    target_down_hint = count_patterns(target_text, DOWN_HINT_PATTERNS)

    low_vol = count_patterns(text, LOW_VOL_PATTERNS)
    high_vol = count_patterns(text, HIGH_VOL_PATTERNS)
    safe_haven = count_patterns(text, SAFE_HAVEN_PATTERNS)
    oil_demand_concern = count_patterns(text, OIL_DEMAND_CONCERN_PATTERNS)
    fx_stress = count_patterns(text, FX_STRESS_PATTERNS)
    total_events = sum(category_counts.values())
    target_events = sum(target_category_counts.values())

    features = {
        "summary_chars": len(text),
        "sentence_count": len(sentences),
        "market_trend_count": category_counts["market_trend"],
        "volatility_risk_count": category_counts["volatility_risk"],
        "global_equity_count": category_counts["global_equity"],
        "safe_haven_gold_count": category_counts["safe_haven_gold"],
        "energy_oil_count": category_counts["energy_oil"],
        "fx_currency_count": category_counts["fx_currency"],
        "macro_policy_count": category_counts["macro_policy"],
        "positive_count": positive,
        "negative_count": negative,
        "uncertainty_count": count_patterns(text, (r"\buncertain(?:ty)?\b", r"\bconcern(?:s)?\b")),
        "up_hint_count": up_hint,
        "down_hint_count": down_hint,
        "low_volatility_count": low_vol,
        "high_volatility_count": high_vol,
        "safe_haven_count": safe_haven,
        "oil_demand_concern_count": oil_demand_concern,
        "fx_stress_count": fx_stress,
        "target_sentence_count": len(target_sentences),
        "target_positive_count": target_positive,
        "target_negative_count": target_negative,
        "target_up_hint_count": target_up_hint,
        "target_down_hint_count": target_down_hint,
        "target_volatility_count": target_category_counts["volatility_risk"],
        "target_trend_count": target_category_counts["market_trend"],
        "net_polarity": positive - negative,
        "target_net_polarity": target_positive - target_negative,
        "direction_margin": up_hint - down_hint,
        "target_direction_margin": target_up_hint - target_down_hint,
        "event_density": total_events / max(len(sentences), 1),
        "target_event_density": target_events / max(len(target_sentences), 1),
        "has_low_volatility": float(low_vol > 0),
        "has_high_volatility": float(high_vol > 0),
        "has_safe_haven": float(safe_haven > 0),
        "has_oil_demand_concern": float(oil_demand_concern > 0),
        "has_fx_stress": float(fx_stress > 0),
    }
    vector = np.asarray([features[name] for name in EVENT_FEATURE_NAMES], dtype=np.float32)
    audit = {
        "category_counts": category_counts,
        "target_category_counts": target_category_counts,
        "direction": {
            "positive_count": positive,
            "negative_count": negative,
            "up_hint_count": up_hint,
            "down_hint_count": down_hint,
            "target_positive_count": target_positive,
            "target_negative_count": target_negative,
            "target_up_hint_count": target_up_hint,
            "target_down_hint_count": target_down_hint,
        },
        "target_aliases": list(aliases),
        "target_sentences": target_sentences,
    }
    return vector, audit


def token_rows_for_summary(
    dataset: str,
    raw_summary_id: str,
    text: str,
) -> tuple[np.ndarray, dict]:
    vector, audit = vectorize_summary(text, dataset)
    tokens = [
        {"token": name, "count": int(count)}
        for name, count in audit["category_counts"].items()
        if int(count) > 0
    ]
    target_tokens = [
        {"token": name, "count": int(count)}
        for name, count in audit["target_category_counts"].items()
        if int(count) > 0
    ]
    row = {
        "schema_version": SCHEMA_VERSION,
        "sample_id": f"{dataset}_{raw_summary_id}",
        "dataset": dataset,
        "raw_summary_id": raw_summary_id,
        "tokens": tokens,
        "target_tokens": target_tokens,
        "direction": audit["direction"],
        "target_aliases": audit["target_aliases"],
        "target_sentences": audit["target_sentences"],
        "feature_values": {
            name: float(value) for name, value in zip(EVENT_FEATURE_NAMES, vector)
        },
    }
    return vector, row


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    summary_dir = data_root / "finance" / "gpt_summary"
    output_path = Path(args.output)
    datasets = parse_datasets(args.datasets)

    if not summary_dir.exists():
        raise FileNotFoundError(f"Missing TimeCAP finance summary directory: {summary_dir}")

    summary_paths = sorted(summary_dir.glob("*.txt"), key=lambda path: int(path.stem))
    if args.limit is not None:
        summary_paths = summary_paths[: max(0, args.limit)]

    sample_ids: list[str] = []
    raw_summary_ids: list[str] = []
    features: list[np.ndarray] = []
    audit_rows: list[dict] = []

    for dataset in datasets:
        for path in summary_paths:
            text = compact_text(path.read_text(encoding="utf-8", errors="ignore"), max_chars=args.max_text_chars)
            vector, row = token_rows_for_summary(dataset, path.stem, text)
            sample_ids.append(row["sample_id"])
            raw_summary_ids.append(path.stem)
            features.append(vector)
            audit_rows.append(row)

    feature_array = (
        np.stack(features, axis=0).astype(np.float32)
        if features
        else np.zeros((0, len(EVENT_FEATURE_NAMES)), dtype=np.float32)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        sample_ids=np.asarray(sample_ids, dtype="U96"),
        raw_summary_ids=np.asarray(raw_summary_ids, dtype="U32"),
        feature_names=np.asarray(EVENT_FEATURE_NAMES, dtype="U64"),
        features=feature_array,
    )
    audit_path = output_path.with_suffix(".jsonl")
    write_jsonl(audit_path, audit_rows)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "data_root": str(data_root),
        "summary_dir": str(summary_dir),
        "output": str(output_path),
        "audit_jsonl": str(audit_path),
        "datasets": datasets,
        "raw_summaries": len(summary_paths),
        "records": len(sample_ids),
        "feature_dim": len(EVENT_FEATURE_NAMES),
        "feature_names": list(EVENT_FEATURE_NAMES),
        "max_text_chars": args.max_text_chars,
        "method": "deterministic_keyword_event_tokens_from_timecap_gpt_summary",
        "llm_usage": "none",
    }
    write_json(output_path.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
