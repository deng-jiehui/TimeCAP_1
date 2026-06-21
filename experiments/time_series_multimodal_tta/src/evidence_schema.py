from __future__ import annotations

import re

SCHEMA_VERSION = "v1"

FEATURES = {
    "weather": (
        "humidity",
        "pressure",
        "temperature",
        "wind_speed",
        "wind_direction",
    ),
    "finance": (
        "sp500",
        "vix",
        "nikkei",
        "ftse100",
        "gold",
        "crude_oil",
        "eur_usd",
        "usd_jpy",
        "usd_cny",
    ),
    "healthcare_positive": (
        "specimens_tested",
        "positive_a",
        "positive_b",
        "positive_ratio",
        "positive_a_ratio",
        "positive_b_ratio",
    ),
    "healthcare_mortality": (
        "influenza_deaths",
        "pneumonia_deaths",
        "total_deaths",
        "mortality_ratio",
    ),
}

ALLOWED_LEVELS = {"low", "mid", "high"}
ALLOWED_TRENDS = {"rising", "falling", "stable"}
ALLOWED_STRENGTH = {"low", "medium", "high"}
ALLOWED_UNCERTAINTY = {"low", "medium", "high"}
ALLOWED_SUPPORTS = {
    "weather": {"rain", "not_rain", "neutral"},
    "finance": {"increase", "decrease", "neutral"},
    "healthcare_positive": {"exceed", "not_exceed", "neutral"},
    "healthcare_mortality": {"exceed", "not_exceed", "neutral"},
}


def dataset_parts(dataset: str) -> tuple[str, str]:
    if "_" not in dataset:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return dataset.split("_", 1)


def feature_key_for(dataset: str) -> str:
    domain, subset = dataset_parts(dataset)
    if domain == "healthcare":
        return f"{domain}_{subset}"
    return domain


def features_for_dataset(dataset: str) -> tuple[str, ...]:
    return FEATURES[feature_key_for(dataset)]


def supports_for_dataset(dataset: str) -> set[str]:
    return ALLOWED_SUPPORTS[feature_key_for(dataset)]


def sample_id_for(dataset: str, sample_key: int) -> str:
    domain, subset = dataset_parts(dataset)
    if domain == "weather":
        return f"{subset}_{sample_key}"
    if domain == "finance":
        return f"{sample_key}"
    return f"{sample_key}_{subset}"


def task_name_for(dataset: str) -> str:
    domain, subset = dataset_parts(dataset)
    if domain == "weather":
        return f"weather_{subset}_rain_next_24h"
    if domain == "finance":
        return f"finance_{subset}_next_day_direction"
    return f"healthcare_{subset}_next_week_threshold"


def state_to_tokens(state: dict) -> str:
    lines = [
        f"<TASK {state['task']}>",
        f"<ID {state['sample_id']}>",
    ]
    for row in state["evidence"]:
        lines.append(
            "<E "
            f"feature={row['feature']} "
            f"span={row['time_span']} "
            f"level={row['level']} "
            f"trend={row['trend']} "
            f"delta={row['delta']} "
            f"support={row['support']} "
            f"strength={row['strength']}"
            ">"
        )
    lines.append(f"<U {state['uncertainty']}>")
    return "\n".join(lines) + "\n"


def validate_evidence_item(dataset: str, item: dict, idx: int) -> list[str]:
    errors = []
    required = {"feature", "time_span", "level", "trend", "start", "end", "mean", "delta", "support", "strength", "score"}
    missing = required - set(item)
    if missing:
        errors.append(f"evidence[{idx}] missing keys: {sorted(missing)}")

    if item.get("feature") not in set(features_for_dataset(dataset)):
        errors.append(f"evidence[{idx}].feature invalid: {item.get('feature')}")
    if item.get("level") not in ALLOWED_LEVELS:
        errors.append(f"evidence[{idx}].level invalid: {item.get('level')}")
    if item.get("trend") not in ALLOWED_TRENDS:
        errors.append(f"evidence[{idx}].trend invalid: {item.get('trend')}")
    if item.get("strength") not in ALLOWED_STRENGTH:
        errors.append(f"evidence[{idx}].strength invalid: {item.get('strength')}")
    if item.get("support") not in supports_for_dataset(dataset):
        errors.append(f"evidence[{idx}].support invalid: {item.get('support')}")

    if not re.match(r"^t-\d+:t0$", item.get("time_span", "")):
        errors.append(f"evidence[{idx}].time_span invalid: {item.get('time_span')}")
    for field in ("start", "end", "mean", "delta", "score"):
        value = item.get(field)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            errors.append(f"evidence[{idx}].{field} must be numeric")
    return errors


def validate_state_payload(dataset: str, state: dict, expected_top_k: int | None = None) -> list[str]:
    errors = []
    required = {"schema_version", "dataset", "sample_id", "task", "evidence", "counter_evidence", "uncertainty"}
    missing = required - set(state)
    if missing:
        errors.append(f"missing top-level keys: {sorted(missing)}")

    if state.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version invalid: {state.get('schema_version')}")
    if state.get("dataset") != dataset:
        errors.append(f"dataset mismatch: {state.get('dataset')} != {dataset}")
    if state.get("task") != task_name_for(dataset):
        errors.append(f"task mismatch: {state.get('task')} != {task_name_for(dataset)}")
    if state.get("uncertainty") not in ALLOWED_UNCERTAINTY:
        errors.append(f"uncertainty invalid: {state.get('uncertainty')}")

    evidence = state.get("evidence", [])
    if not isinstance(evidence, list):
        errors.append("evidence must be a list")
    else:
        for idx, item in enumerate(evidence):
            if isinstance(item, dict):
                errors.extend(validate_evidence_item(dataset, item, idx))
            else:
                errors.append(f"evidence[{idx}] must be a dict")

    if not isinstance(state.get("counter_evidence", []), list):
        errors.append("counter_evidence must be a list")

    if expected_top_k is not None and isinstance(evidence, list):
        expected = min(expected_top_k, len(features_for_dataset(dataset)))
        if len(evidence) != expected:
            errors.append(f"evidence length mismatch: {len(evidence)} != expected {expected}")

    return errors


def evidence_summary_text(state: dict) -> str:
    return " | ".join(
        f"{row['feature']}[{row['trend']}->{row['support']}]"
        for row in state.get("evidence", [])
    )
