from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "timecap"
    / "finance_controlled_event_tokens.npz"
)
SCHEMA_VERSION = "timecap_finance_controlled_event_rules_v1"
TIMECAP_FINANCE_DATASETS = ("finance_sp500", "finance_nikkei")
TARGET_ASSET = {"finance_sp500": "sp500", "finance_nikkei": "nikkei"}
TARGET_ALIASES = {
    "finance_sp500": ("s&p 500", "sp500", "s&p"),
    "finance_nikkei": ("nikkei 225", "nikkei"),
}

ASSET_PATTERNS = {
    "sp500": (r"\bs&p 500\b", r"\bsp500\b", r"\bs&p\b"),
    "nikkei": (r"\bnikkei(?: 225)?\b",),
    "vix": (r"\bvix\b", r"\bfear index\b"),
    "ftse": (r"\bftse(?: 100)?\b",),
    "gold": (r"\bgold\b", r"\bsafe[- ]haven\b", r"\bflight to safety\b"),
    "oil": (r"\bcrude oil\b", r"\boil\b", r"\benergy\b"),
    "eur_usd": (r"\beur/usd\b", r"\beuro\b"),
    "usd_jpy": (r"\busd/jpy\b", r"\byen\b"),
    "usd_cny": (r"\busd/cny\b", r"\byuan\b"),
    "macro": (
        r"\binflation\b",
        r"\bcentral bank(?:s)?\b",
        r"\beconomic\b",
        r"\bgrowth\b",
        r"\btrade\b",
        r"\binvestment\b",
        r"\bpolicy\b",
    ),
}

EVENT_TYPE_BY_ASSET = {
    "vix": "volatility_state",
    "ftse": "global_equity_state",
    "gold": "safe_haven_state",
    "oil": "energy_state",
    "eur_usd": "fx_state",
    "usd_jpy": "fx_state",
    "usd_cny": "fx_state",
    "macro": "macro_policy_state",
}

UP_PATTERNS = (
    r"\bupward\b",
    r"\buptrend\b",
    r"\brising\b",
    r"\brise\b",
    r"\brose\b",
    r"\brisen\b",
    r"\bincrease(?:d|s|ing)?\b",
    r"\bhigher\b",
    r"\bgrowth\b",
    r"\bgrowing\b",
    r"\brebound(?:ed|ing)?\b",
    r"\brecover(?:ed|y|ies|ing)?\b",
    r"\bappreciat(?:ed|ing|ion)\b",
    r"\bpositive momentum\b",
    r"\binvestor confidence\b",
    r"\bbullish\b",
)
DOWN_PATTERNS = (
    r"\bdownward\b",
    r"\bdowntrend\b",
    r"\bdeclin(?:e|ed|es|ing)\b",
    r"\bdecrease(?:d|s|ing)?\b",
    r"\bfell\b",
    r"\bfall(?:ing|en)?\b",
    r"\blower\b",
    r"\bweak(?:er|ening|ness)?\b",
    r"\bdepreciat(?:ed|ing|ion)\b",
    r"\bbearish\b",
)
STABLE_PATTERNS = (
    r"\bstable\b",
    r"\bsteady\b",
    r"\bflat\b",
    r"\bminimal(?:ly)?\b",
    r"\bunchanged\b",
    r"\brange[- ]bound\b",
)
FORWARD_PATTERNS = (
    r"\bmay\b",
    r"\bcould\b",
    r"\bmight\b",
    r"\bpotential(?:ly)?\b",
    r"\boutlook\b",
    r"\bexpect(?:ed|ations?|ing)?\b",
    r"\banticipat(?:e|ed|es|ing|ion)\b",
    r"\blikely\b",
    r"\bfuture\b",
    r"\bnext\b",
    r"\bforecast\b",
    r"\brisk(?:s)?\b",
    r"\bpressure(?:s)?\b",
    r"\bconcern(?:s)?\b",
)
LOW_VOL_PATTERNS = (
    r"\blow and stable\b",
    r"\brelatively low\b",
    r"\bvolatility.*decreas(?:ed|ing|e)\b",
    r"\bvix.*decreas(?:ed|ing|e)\b",
    r"\bdecline in market volatility\b",
)
HIGH_VOL_PATTERNS = (
    r"\belevated\b",
    r"\bhigher uncertainty\b",
    r"\bmarket turbulence\b",
    r"\bmarket disruptions\b",
    r"\bmarket instability\b",
    r"\bvolatility.*increas(?:ed|ing|e)\b",
    r"\bvix.*increas(?:ed|ing|e)\b",
)
OIL_DEMAND_UP_PATTERNS = (
    r"\brising energy demand\b",
    r"\bincreased? demand\b",
    r"\beconomic upswing\b",
)
OIL_DEMAND_DOWN_PATTERNS = (
    r"\bdemand concern(?:s)?\b",
    r"\bweak(?:er|ening)? demand\b",
    r"\bglobal demand concern(?:s)?\b",
)
OIL_SUPPLY_SHOCK_PATTERNS = (
    r"\bsupply shock\b",
    r"\bsupply disruption(?:s)?\b",
    r"\binflationary pressure(?:s)?\b",
)
FX_STRESS_PATTERNS = (
    r"\bcurrency market adjustment(?:s)?\b",
    r"\bexchange rate volatility\b",
    r"\bdepreciat(?:ed|ing|ion)\b",
    r"\bweakening\b",
)
RISK_ON_PATTERNS = (
    r"\briskier assets\b",
    r"\brisk appetite\b",
    r"\binvestor confidence\b",
    r"\bpositive sentiment\b",
    r"\bbullish\b",
)
RISK_OFF_PATTERNS = (
    r"\brisk aversion\b",
    r"\bflight to safety\b",
    r"\bsafe[- ]haven\b",
    r"\buncertain(?:ty)?\b",
    r"\bturbulence\b",
    r"\bconcern(?:s)?\b",
)

CONFIDENCE_VALUE = {"low": 1.0, "medium": 2.0, "high": 3.0}
POLARITY_VALUE = {
    "support_up": 1.0,
    "support_stable": 0.0,
    "support_down": -1.0,
    "mixed": 0.0,
    "unknown": 0.0,
}

FEATURE_NAMES = (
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
    "controlled_event_count",
    "controlled_target_event_count",
    "state_support_up_count",
    "state_support_down_count",
    "state_support_stable_count",
    "state_support_mixed_count",
    "state_support_unknown_count",
    "forward_support_up_count",
    "forward_support_down_count",
    "forward_support_stable_count",
    "forward_support_mixed_count",
    "forward_support_unknown_count",
    "target_state_support_up_count",
    "target_state_support_down_count",
    "target_forward_support_up_count",
    "target_forward_support_down_count",
    "risk_on_count",
    "risk_off_count",
    "risk_mixed_count",
    "risk_unknown_count",
    "forward_event_count",
    "descriptive_event_count",
    "mean_confidence",
    "target_mean_confidence",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build finance-only controlled event records from original TimeCAP "
            "finance gpt_summary files. This is a deterministic ablation: no LLM "
            "calls are made and no FNSPID data is read."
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
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def compact_text(value: str, max_chars: int = 4000) -> str:
    return re.sub(r"\s+", " ", value or "").strip()[:max_chars]


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def parse_datasets(value: str) -> list[str]:
    datasets = [part.strip() for part in value.split(",") if part.strip()]
    invalid = [name for name in datasets if name not in TIMECAP_FINANCE_DATASETS]
    if invalid:
        raise ValueError(f"Unsupported TimeCAP finance dataset(s): {invalid}")
    if not datasets:
        raise ValueError("--datasets must contain at least one dataset.")
    return datasets


def split_sentences(text: str) -> list[str]:
    placeholders = {
        "U.S.": "U<DOT>S<DOT>",
        "U.K.": "U<DOT>K<DOT>",
        "E.U.": "E<DOT>U<DOT>",
    }
    protected = text or ""
    for source, target in placeholders.items():
        protected = protected.replace(source, target)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n+", protected)
    sentences = []
    for part in parts:
        restored = part.strip()
        for source, target in placeholders.items():
            restored = restored.replace(target, source)
        if restored:
            sentences.append(restored)
    return sentences or ([text.strip()] if text.strip() else [])


def count_patterns(text: str, patterns: tuple[str, ...]) -> int:
    lower = (text or "").lower()
    return int(sum(len(re.findall(pattern, lower)) for pattern in patterns))


def has_pattern(text: str, patterns: tuple[str, ...]) -> bool:
    return count_patterns(text, patterns) > 0


def sentence_assets(sentence: str, dataset: str) -> list[str]:
    lower = sentence.lower()
    assets = [
        asset
        for asset, patterns in ASSET_PATTERNS.items()
        if any(re.search(pattern, lower) for pattern in patterns)
    ]
    target = TARGET_ASSET[dataset]
    if any(alias in lower for alias in TARGET_ALIASES[dataset]) and target not in assets:
        assets.insert(0, target)
    if not assets and has_pattern(lower, ASSET_PATTERNS["macro"]):
        assets.append("macro")
    return assets or ["unknown"]


def event_type_for_asset(asset: str, dataset: str) -> str:
    if asset == TARGET_ASSET[dataset]:
        return "target_index_state"
    if asset in {"sp500", "nikkei", "ftse"}:
        return "global_equity_state"
    return EVENT_TYPE_BY_ASSET.get(asset, "unknown")


def direction_from_text(text: str) -> str:
    up = has_pattern(text, UP_PATTERNS)
    down = has_pattern(text, DOWN_PATTERNS)
    stable = has_pattern(text, STABLE_PATTERNS)
    if up and down:
        return "mixed"
    if up:
        return "up"
    if down:
        return "down"
    if stable:
        return "stable"
    return "unknown"


def confidence_for(sentence: str, state_direction: str, forward_direction: str) -> str:
    lower = sentence.lower()
    if state_direction == "mixed" or forward_direction == "mixed":
        return "medium"
    if forward_direction != "unknown":
        return "medium" if has_pattern(lower, (r"\bmay\b", r"\bcould\b", r"\bmight\b", r"\bpotential(?:ly)?\b")) else "high"
    if state_direction in {"up", "down", "stable"}:
        return "medium"
    return "low"


def oil_polarity(text: str, direction: str) -> str:
    lower = text.lower()
    if has_pattern(lower, OIL_DEMAND_DOWN_PATTERNS):
        return "support_down"
    if has_pattern(lower, OIL_SUPPLY_SHOCK_PATTERNS):
        return "support_down"
    if has_pattern(lower, OIL_DEMAND_UP_PATTERNS):
        return "support_up"
    if direction == "down":
        return "mixed"
    if direction == "up":
        return "mixed"
    if direction == "stable":
        return "support_stable"
    return "unknown"


def macro_polarity(text: str, direction: str) -> str:
    lower = text.lower()
    if re.search(r"\binflation(?:ary)? pressure", lower) or re.search(r"\bpolicy tightening\b", lower):
        return "support_down"
    if re.search(r"\bpolicy easing\b", lower) or re.search(r"\beconomic upswing\b", lower):
        return "support_up"
    if "growth" in lower and direction == "up":
        return "support_up"
    if direction == "down":
        return "support_down"
    if direction == "stable":
        return "support_stable"
    return "unknown"


def polarity_for_asset(asset: str, event_type: str, direction: str, sentence: str) -> str:
    if direction == "unknown":
        return "unknown"
    if direction == "mixed":
        return "mixed"
    if event_type == "target_index_state":
        return {"up": "support_up", "down": "support_down", "stable": "support_stable"}[direction]
    if event_type == "volatility_state":
        return {"up": "support_down", "down": "support_up", "stable": "support_stable"}[direction]
    if event_type == "global_equity_state":
        return {"up": "support_up", "down": "support_down", "stable": "support_stable"}[direction]
    if event_type == "safe_haven_state":
        return {"up": "support_down", "down": "support_up", "stable": "support_stable"}[direction]
    if event_type == "energy_state":
        return oil_polarity(sentence, direction)
    if event_type == "fx_state":
        if has_pattern(sentence, FX_STRESS_PATTERNS):
            return "support_down"
        return "support_stable" if direction == "stable" else "mixed"
    if event_type == "macro_policy_state":
        return macro_polarity(sentence, direction)
    return "unknown"


def state_phrase_for(asset: str, event_type: str, direction: str, polarity: str, sentence: str) -> str:
    lower = sentence.lower()
    if event_type == "target_index_state":
        return {
            "up": "target_up",
            "down": "target_down",
            "stable": "target_stable",
            "mixed": "target_mixed",
        }.get(direction, "unknown")
    if event_type == "volatility_state":
        return {
            "up": "volatility_up",
            "down": "volatility_down",
            "stable": "volatility_stable",
        }.get(direction, "unknown")
    if event_type == "safe_haven_state":
        return {"up": "safe_haven_up", "down": "safe_haven_down"}.get(direction, "unknown")
    if event_type == "energy_state":
        if has_pattern(lower, OIL_SUPPLY_SHOCK_PATTERNS):
            return "oil_supply_shock"
        if polarity == "support_up":
            return "oil_demand_up"
        if polarity == "support_down":
            return "oil_demand_down"
        return "unknown"
    if event_type == "fx_state":
        return "fx_stress_up" if polarity == "support_down" else "fx_stress_down" if polarity == "support_up" else "unknown"
    if event_type == "macro_policy_state":
        if "tightening" in lower:
            return "policy_tightening"
        if "easing" in lower:
            return "policy_easing"
        if polarity == "support_up":
            return "macro_growth_up"
        if polarity == "support_down":
            return "macro_growth_down"
    if polarity == "support_up":
        return "risk_on"
    if polarity == "support_down":
        return "risk_off"
    return "unknown"


def risk_regime_for(sentence: str, polarity: str) -> str:
    lower = sentence.lower()
    risk_on = has_pattern(lower, RISK_ON_PATTERNS) or polarity == "support_up"
    risk_off = has_pattern(lower, RISK_OFF_PATTERNS) or polarity == "support_down"
    if risk_on and risk_off:
        return "mixed"
    if risk_on:
        return "risk_on"
    if risk_off:
        return "risk_off"
    return "unknown"


def controlled_events_for_summary(text: str, dataset: str) -> list[dict]:
    events: list[dict] = []
    for sent_idx, sentence in enumerate(split_sentences(text)):
        lower = sentence.lower()
        assets = sentence_assets(sentence, dataset)
        state_direction = direction_from_text(sentence)
        has_forward = has_pattern(lower, FORWARD_PATTERNS)
        forward_direction = state_direction if has_forward else "unknown"
        horizon = "short_term" if has_forward else "past_window"
        evidence_role = "forward_looking" if has_forward else "descriptive_state"

        for asset in assets:
            event_type = event_type_for_asset(asset, dataset)
            state_polarity = polarity_for_asset(asset, event_type, state_direction, sentence)
            forward_polarity = (
                polarity_for_asset(asset, event_type, forward_direction, sentence)
                if forward_direction != "unknown"
                else "unknown"
            )
            polarity = forward_polarity if forward_polarity != "unknown" else state_polarity
            confidence = confidence_for(sentence, state_direction, forward_direction)
            events.append(
                {
                    "asset": asset,
                    "event_type": event_type,
                    "state_direction": state_direction,
                    "forward_direction": forward_direction,
                    "horizon": horizon,
                    "evidence_role": evidence_role,
                    "state_polarity_for_target": state_polarity,
                    "forward_polarity_for_target": forward_polarity,
                    "polarity_for_target": polarity,
                    "confidence": confidence,
                    "state_phrase": state_phrase_for(asset, event_type, state_direction, polarity, sentence),
                    "risk_regime": risk_regime_for(sentence, polarity),
                    "sentence_index": sent_idx,
                    "rationale": compact_text(sentence, max_chars=240),
                }
            )
    return events


def polarity_counts(events: list[dict], field: str, target_only: bool = False, dataset: str | None = None) -> Counter:
    target = TARGET_ASSET[dataset] if dataset else None
    rows = [event for event in events if not target_only or event["asset"] == target]
    return Counter(event.get(field, "unknown") for event in rows)


def vectorize_controlled(text: str, dataset: str) -> tuple[np.ndarray, dict]:
    text = compact_text(text, max_chars=10_000)
    sentences = split_sentences(text)
    events = controlled_events_for_summary(text, dataset)
    target = TARGET_ASSET[dataset]
    target_events = [event for event in events if event["asset"] == target]
    target_sentence_indices = sorted({event["sentence_index"] for event in target_events})

    state_counts = polarity_counts(events, "state_polarity_for_target")
    forward_counts = polarity_counts(events, "forward_polarity_for_target")
    target_state_counts = polarity_counts(events, "state_polarity_for_target", target_only=True, dataset=dataset)
    target_forward_counts = polarity_counts(events, "forward_polarity_for_target", target_only=True, dataset=dataset)
    risk_counts = Counter(event["risk_regime"] for event in events)
    event_type_counts = Counter(event["event_type"] for event in events)

    conf_values = [CONFIDENCE_VALUE[event["confidence"]] for event in events]
    target_conf_values = [CONFIDENCE_VALUE[event["confidence"]] for event in target_events]
    forward_event_count = sum(1 for event in events if event["forward_direction"] != "unknown")
    descriptive_event_count = sum(1 for event in events if event["evidence_role"] == "descriptive_state")
    low_volatility_count = sum(
        1
        for event in events
        if event["event_type"] == "volatility_state" and event["state_direction"] == "down"
    )
    high_volatility_count = sum(
        1
        for event in events
        if event["event_type"] == "volatility_state" and event["state_direction"] == "up"
    )
    safe_haven_count = sum(1 for event in events if event["event_type"] == "safe_haven_state")
    oil_demand_concern_count = sum(
        1
        for event in events
        if event["event_type"] == "energy_state" and event["state_phrase"] in {"oil_demand_down", "oil_supply_shock"}
    )
    fx_stress_count = sum(1 for event in events if event["event_type"] == "fx_state" and event["polarity_for_target"] == "support_down")

    features = {
        "summary_chars": len(text),
        "sentence_count": len(sentences),
        "market_trend_count": event_type_counts["target_index_state"] + event_type_counts["global_equity_state"],
        "volatility_risk_count": event_type_counts["volatility_state"],
        "global_equity_count": event_type_counts["global_equity_state"],
        "safe_haven_gold_count": event_type_counts["safe_haven_state"],
        "energy_oil_count": event_type_counts["energy_state"],
        "fx_currency_count": event_type_counts["fx_state"],
        "macro_policy_count": event_type_counts["macro_policy_state"],
        "positive_count": state_counts["support_up"],
        "negative_count": state_counts["support_down"],
        "uncertainty_count": state_counts["mixed"] + state_counts["unknown"] + risk_counts["mixed"],
        "up_hint_count": forward_counts["support_up"],
        "down_hint_count": forward_counts["support_down"],
        "low_volatility_count": low_volatility_count,
        "high_volatility_count": high_volatility_count,
        "safe_haven_count": safe_haven_count,
        "oil_demand_concern_count": oil_demand_concern_count,
        "fx_stress_count": fx_stress_count,
        "target_sentence_count": len(target_sentence_indices),
        "target_positive_count": target_state_counts["support_up"],
        "target_negative_count": target_state_counts["support_down"],
        "target_up_hint_count": target_forward_counts["support_up"],
        "target_down_hint_count": target_forward_counts["support_down"],
        "target_volatility_count": sum(1 for event in target_events if event["event_type"] == "volatility_state"),
        "target_trend_count": sum(1 for event in target_events if event["event_type"] == "target_index_state"),
        "net_polarity": state_counts["support_up"] - state_counts["support_down"],
        "target_net_polarity": target_state_counts["support_up"] - target_state_counts["support_down"],
        "direction_margin": forward_counts["support_up"] - forward_counts["support_down"],
        "target_direction_margin": target_forward_counts["support_up"] - target_forward_counts["support_down"],
        "event_density": len(events) / max(len(sentences), 1),
        "target_event_density": len(target_events) / max(len(target_sentence_indices), 1),
        "has_low_volatility": float(low_volatility_count > 0),
        "has_high_volatility": float(high_volatility_count > 0),
        "has_safe_haven": float(safe_haven_count > 0),
        "has_oil_demand_concern": float(oil_demand_concern_count > 0),
        "has_fx_stress": float(fx_stress_count > 0),
        "controlled_event_count": len(events),
        "controlled_target_event_count": len(target_events),
        "state_support_up_count": state_counts["support_up"],
        "state_support_down_count": state_counts["support_down"],
        "state_support_stable_count": state_counts["support_stable"],
        "state_support_mixed_count": state_counts["mixed"],
        "state_support_unknown_count": state_counts["unknown"],
        "forward_support_up_count": forward_counts["support_up"],
        "forward_support_down_count": forward_counts["support_down"],
        "forward_support_stable_count": forward_counts["support_stable"],
        "forward_support_mixed_count": forward_counts["mixed"],
        "forward_support_unknown_count": forward_counts["unknown"],
        "target_state_support_up_count": target_state_counts["support_up"],
        "target_state_support_down_count": target_state_counts["support_down"],
        "target_forward_support_up_count": target_forward_counts["support_up"],
        "target_forward_support_down_count": target_forward_counts["support_down"],
        "risk_on_count": risk_counts["risk_on"],
        "risk_off_count": risk_counts["risk_off"],
        "risk_mixed_count": risk_counts["mixed"],
        "risk_unknown_count": risk_counts["unknown"],
        "forward_event_count": forward_event_count,
        "descriptive_event_count": descriptive_event_count,
        "mean_confidence": float(np.mean(conf_values)) if conf_values else 0.0,
        "target_mean_confidence": float(np.mean(target_conf_values)) if target_conf_values else 0.0,
    }
    vector = np.asarray([features[name] for name in FEATURE_NAMES], dtype=np.float32)

    aggregate = {
        "state_polarity_for_target": aggregate_polarity(state_counts),
        "forward_polarity_for_target": aggregate_polarity(forward_counts),
        "risk_regime": aggregate_risk(risk_counts),
        "confidence": aggregate_confidence(conf_values),
    }
    record = {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "target_asset": target,
        "events": events,
        "aggregate": aggregate,
        "feature_values": {name: float(value) for name, value in zip(FEATURE_NAMES, vector)},
    }
    return vector, record


def aggregate_polarity(counts: Counter) -> str:
    up = counts["support_up"]
    down = counts["support_down"]
    stable = counts["support_stable"]
    if up > down and up > stable:
        return "support_up"
    if down > up and down > stable:
        return "support_down"
    if stable > up and stable > down:
        return "support_stable"
    if up or down or stable:
        return "mixed"
    return "unknown"


def aggregate_risk(counts: Counter) -> str:
    on = counts["risk_on"]
    off = counts["risk_off"]
    if on > off:
        return "risk_on"
    if off > on:
        return "risk_off"
    if on or off or counts["mixed"]:
        return "mixed"
    return "unknown"


def aggregate_confidence(values: list[float]) -> str:
    if not values:
        return "low"
    mean_value = float(np.mean(values))
    if mean_value >= 2.5:
        return "high"
    if mean_value >= 1.5:
        return "medium"
    return "low"


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    summary_dir = data_root / "finance" / "gpt_summary"
    if not summary_dir.exists():
        raise FileNotFoundError(f"Missing TimeCAP finance summary directory: {summary_dir}")

    datasets = parse_datasets(args.datasets)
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
            vector, row = vectorize_controlled(text, dataset)
            row["sample_id"] = f"{dataset}_{path.stem}"
            row["raw_summary_id"] = path.stem
            sample_ids.append(row["sample_id"])
            raw_summary_ids.append(path.stem)
            features.append(vector)
            audit_rows.append(row)

    feature_array = (
        np.stack(features, axis=0).astype(np.float32)
        if features
        else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        sample_ids=np.asarray(sample_ids, dtype="U96"),
        raw_summary_ids=np.asarray(raw_summary_ids, dtype="U32"),
        feature_names=np.asarray(FEATURE_NAMES, dtype="U96"),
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
        "feature_dim": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "max_text_chars": args.max_text_chars,
        "method": "deterministic_controlled_events_from_timecap_finance_gpt_summary",
        "llm_usage": "none",
        "data_scope": "original_timecap_finance_only",
    }
    write_json(output_path.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
