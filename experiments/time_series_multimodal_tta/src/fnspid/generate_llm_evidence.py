from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from llm_evidence_client import OpenAICompatibleLLMClient, load_env_files

try:
    from .common import OUTPUT_ROOT, RAW_JSONL, REPO_ROOT, read_jsonl, write_json, write_jsonl
except ImportError:
    from common import OUTPUT_ROOT, RAW_JSONL, REPO_ROOT, read_jsonl, write_json, write_jsonl


SCHEMA_VERSION = "fnspid_llm_v1"
TASK_NAME = "next_day_stock_direction"
FEATURES = (
    "price_momentum_20d",
    "price_momentum_5d",
    "volatility_5d",
    "volume_zscore_20d",
    "news_attention",
)
LEVELS = {"low", "mid", "high"}
TRENDS = {"falling", "stable", "rising"}
SUPPORTS = {"down", "stable", "up"}
STRENGTHS = {"low", "medium", "high"}
UNCERTAINTIES = {"low", "medium", "high"}

DEFAULT_CACHE_ROOT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "cache"
    / "fnspid_llm_evidence"
)
DEFAULT_OUTPUT = OUTPUT_ROOT / "fnspid_subset_llm_structured.jsonl"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate cached LLM structured evidence states for the FNSPID subset."
    )
    parser.add_argument("--input", default=str(RAW_JSONL))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--cache_root", default=str(DEFAULT_CACHE_ROOT))
    parser.add_argument("--variant", default=SCHEMA_VERSION)
    parser.add_argument("--mode", choices=["online", "cached", "refresh"], default="online")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--continue_on_error", action="store_true", default=False)
    parser.add_argument("--max_news_chars", type=int, default=900)
    parser.add_argument("--max_price_rows", type=int, default=20)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=1200)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--thinking_type", choices=["enabled", "disabled"], default="disabled")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "model"


def parse_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def price_signals(record: dict[str, Any]) -> dict[str, float]:
    rows = record.get("x_price", [])
    closes = [parse_float(row.get("adj_close", row.get("close"))) for row in rows]
    last = closes[-1] if closes else 0.0
    first = closes[0] if closes else last
    fifth = closes[-6] if len(closes) >= 6 else first
    return {
        "price_momentum_20d": (last / first - 1.0) if first else 0.0,
        "price_momentum_5d": (last / fifth - 1.0) if fifth else 0.0,
        "volatility_5d": parse_float(rows[-1].get("volatility_5d")) if rows else 0.0,
        "volume_zscore_20d": parse_float(rows[-1].get("volume_zscore_20d")) if rows else 0.0,
        "news_attention": float(len(record.get("news_texts", []))),
    }


def compact_text(value: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", value or "").strip()
    return text[:max_chars]


def build_context_text(record: dict[str, Any], max_news_chars: int, max_price_rows: int) -> str:
    signals = price_signals(record)
    price_rows = record.get("x_price", [])[-max_price_rows:]
    lines = [
        "Use only information available at prediction_date. Do not use the ground-truth label or next_return.",
        f"ticker: {record.get('ticker', '')}",
        f"prediction_date: {record.get('prediction_date', '')}",
        f"history_window: {record.get('history_window_start', '')} to {record.get('history_window_end', '')}",
        "derived_numeric_signals:",
        json.dumps(signals, ensure_ascii=True, sort_keys=True),
        "recent_price_rows:",
    ]
    for row in price_rows:
        lines.append(
            "  "
            + json.dumps(
                {
                    "date": row.get("date"),
                    "adj_close": row.get("adj_close", row.get("close")),
                    "return_1d": row.get("return_1d"),
                    "volatility_5d": row.get("volatility_5d"),
                    "volume_zscore_20d": row.get("volume_zscore_20d"),
                },
                ensure_ascii=True,
                sort_keys=True,
            )
        )
    lines.append("retrieved_news:")
    for idx, news in enumerate(record.get("news_texts", []), start=1):
        title = compact_text(news.get("title", ""), max_news_chars)
        body = compact_text(news.get("text", ""), max_news_chars)
        lines.append(
            f"  [{idx}] date={news.get('publish_date', '')} source={news.get('source', '')} "
            f"title={title}"
        )
        if body:
            lines.append(f"      text={body}")
    return "\n".join(lines)


def build_messages(record: dict[str, Any], max_news_chars: int, max_price_rows: int) -> list[dict[str, str]]:
    context = build_context_text(record, max_news_chars=max_news_chars, max_price_rows=max_price_rows)
    system = (
        "You are a strict financial evidence-state generator. Return only one JSON object. "
        "Do not add markdown fences or extra commentary."
    )
    user = "\n".join(
        [
            "Task: compress price history and retrieved financial news into a structured evidence state.",
            f"sample_id: {record.get('sample_id')}",
            f"schema_version: {SCHEMA_VERSION}",
            f"dataset: fnspid_subset",
            f"task: {TASK_NAME}",
            "Return this JSON shape:",
            "{",
            f'  "schema_version": "{SCHEMA_VERSION}",',
            '  "dataset": "fnspid_subset",',
            '  "sample_id": "<sample_id>",',
            f'  "task": "{TASK_NAME}",',
            '  "evidence": [',
            "    {",
            '      "feature": "one of the allowed features",',
            '      "level": "low|mid|high",',
            '      "trend": "falling|stable|rising",',
            '      "support": "down|stable|up",',
            '      "strength": "low|medium|high",',
            '      "value": 0.0,',
            '      "rationale": "short auditable reason using available evidence"',
            "    }",
            "  ],",
            '  "counter_evidence": [],',
            '  "uncertainty": "low|medium|high"',
            "}",
            "",
            "Requirements:",
            f"- return exactly {len(FEATURES)} evidence items",
            f"- use each allowed feature exactly once, in this order: {', '.join(FEATURES)}",
            "- for value, copy the matching derived_numeric_signals value as a number",
            "- support means the direction this evidence supports for next trading-day adjusted-close movement",
            "- do not include label, next_return, or future information",
            "- if news is broad market news rather than ticker-specific, lower its strength and increase uncertainty",
            "",
            "Context:",
            context,
        ]
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def normalize_enum(value: Any, allowed: set[str], aliases: dict[str, str] | None = None) -> str:
    text = str(value or "").strip().lower().replace(" ", "_")
    if aliases and text in aliases:
        text = aliases[text]
    if text not in allowed:
        return ""
    return text


def normalize_state(raw: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    signals = price_signals(record)
    evidence = []
    raw_items = raw.get("evidence", [])
    if not isinstance(raw_items, list):
        raw_items = []
    by_feature = {}
    for item in raw_items:
        if isinstance(item, dict):
            feature = str(item.get("feature", "")).strip().lower()
            if feature in FEATURES and feature not in by_feature:
                by_feature[feature] = item

    for feature in FEATURES:
        item = dict(by_feature.get(feature, {}))
        evidence.append(
            {
                "feature": feature,
                "level": normalize_enum(
                    item.get("level"),
                    LEVELS,
                    aliases={"medium": "mid", "middle": "mid", "neutral": "mid"},
                )
                or "mid",
                "trend": normalize_enum(
                    item.get("trend"),
                    TRENDS,
                    aliases={"up": "rising", "down": "falling", "flat": "stable"},
                )
                or "stable",
                "support": normalize_enum(
                    item.get("support"),
                    SUPPORTS,
                    aliases={"increase": "up", "decrease": "down", "neutral": "stable"},
                )
                or "stable",
                "strength": normalize_enum(item.get("strength"), STRENGTHS) or "medium",
                "value": parse_float(item.get("value"), signals[feature]),
                "rationale": compact_text(str(item.get("rationale", "")), 240),
            }
        )

    uncertainty = normalize_enum(raw.get("uncertainty"), UNCERTAINTIES) or "medium"
    counter_evidence = raw.get("counter_evidence", [])
    if not isinstance(counter_evidence, list):
        counter_evidence = []
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": "fnspid_subset",
        "sample_id": str(record["sample_id"]),
        "task": TASK_NAME,
        "evidence": evidence,
        "counter_evidence": counter_evidence,
        "uncertainty": uncertainty,
    }


def validate_state(state: dict[str, Any]) -> list[str]:
    errors = []
    if state.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version mismatch")
    if state.get("dataset") != "fnspid_subset":
        errors.append("dataset mismatch")
    if state.get("task") != TASK_NAME:
        errors.append("task mismatch")
    if state.get("uncertainty") not in UNCERTAINTIES:
        errors.append("invalid uncertainty")
    evidence = state.get("evidence")
    if not isinstance(evidence, list):
        return errors + ["evidence must be a list"]
    if len(evidence) != len(FEATURES):
        errors.append(f"evidence length {len(evidence)} != {len(FEATURES)}")
    seen = []
    for idx, item in enumerate(evidence):
        if not isinstance(item, dict):
            errors.append(f"evidence[{idx}] must be a dict")
            continue
        seen.append(item.get("feature"))
        if item.get("feature") not in FEATURES:
            errors.append(f"evidence[{idx}] invalid feature: {item.get('feature')}")
        if item.get("level") not in LEVELS:
            errors.append(f"evidence[{idx}] invalid level: {item.get('level')}")
        if item.get("trend") not in TRENDS:
            errors.append(f"evidence[{idx}] invalid trend: {item.get('trend')}")
        if item.get("support") not in SUPPORTS:
            errors.append(f"evidence[{idx}] invalid support: {item.get('support')}")
        if item.get("strength") not in STRENGTHS:
            errors.append(f"evidence[{idx}] invalid strength: {item.get('strength')}")
        if not isinstance(item.get("value"), (int, float)) or isinstance(item.get("value"), bool):
            errors.append(f"evidence[{idx}] value must be numeric")
    if tuple(seen) != FEATURES:
        errors.append(f"feature order mismatch: {seen}")
    return errors


def load_cached(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_cached(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")


def generate_state(
    client: OpenAICompatibleLLMClient,
    record: dict[str, Any],
    retries: int,
    max_news_chars: int,
    max_price_rows: int,
    seed: int,
) -> dict[str, Any]:
    messages = build_messages(record, max_news_chars=max_news_chars, max_price_rows=max_price_rows)
    last_errors = []
    for attempt in range(retries + 1):
        raw = client.chat_json(messages, response_format={"type": "json_object"}, seed=seed + attempt)
        state = normalize_state(raw, record)
        errors = validate_state(state)
        if not errors:
            return state
        last_errors = errors
        messages = [
            {
                "role": "system",
                "content": "Repair the JSON evidence state. Return only one valid JSON object.",
            },
            {
                "role": "user",
                "content": (
                    "Validation errors:\n"
                    + "\n".join(errors)
                    + "\n\nPrevious JSON:\n"
                    + json.dumps(raw, ensure_ascii=True)
                    + "\n\nUse the required schema and feature order exactly."
                ),
            },
        ]
    raise ValueError(f"Failed to generate valid evidence for {record.get('sample_id')}: {last_errors}")


def main() -> None:
    env_candidates = []
    custom_env = os.getenv("TIMECAP_ENV_FILE")
    if custom_env:
        env_candidates.append(Path(custom_env))
    env_candidates.extend(
        [
            Path.cwd() / ".env",
            REPO_ROOT / ".env",
            REPO_ROOT / "experiments" / "time_series_multimodal_tta" / ".env",
        ]
    )
    load_env_files(env_candidates)

    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = args.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    cache_dir = Path(args.cache_root) / args.variant / slugify(model)
    cache_dir.mkdir(parents=True, exist_ok=True)

    client = None
    if args.mode in {"online", "refresh"}:
        extra_payload = {}
        if args.thinking_type:
            extra_payload["thinking"] = {"type": args.thinking_type}
        client = OpenAICompatibleLLMClient(
            base_url=base_url,
            model=model,
            api_key=args.api_key,
            api_key_env=args.api_key_env,
            timeout=args.timeout,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            extra_payload=extra_payload,
        )

    output_rows = []
    failures = []
    generated = 0
    reused = 0
    records = list(read_jsonl(input_path))
    for idx, record in enumerate(records):
        if args.limit is not None and idx >= args.limit:
            break
        sample_id = str(record["sample_id"])
        cache_path = cache_dir / f"{sample_id}.json"
        try:
            if args.mode != "refresh" and cache_path.exists():
                state = load_cached(cache_path)
                errors = validate_state(state)
                if errors:
                    raise ValueError(f"Cached state is invalid: {errors}")
                reused += 1
            elif args.mode == "cached":
                raise FileNotFoundError(f"Missing cached evidence: {cache_path}")
            else:
                if client is None:
                    raise RuntimeError("LLM client was not initialized.")
                state = generate_state(
                    client=client,
                    record=record,
                    retries=args.retries,
                    max_news_chars=args.max_news_chars,
                    max_price_rows=args.max_price_rows,
                    seed=args.seed + idx,
                )
                save_cached(cache_path, state)
                generated += 1

            merged = dict(record)
            merged["evidence_state"] = state
            output_rows.append(merged)
        except Exception as exc:
            failures.append({"sample_id": sample_id, "error": str(exc)})
            if not args.continue_on_error:
                raise
        finally:
            if args.sleep > 0:
                time.sleep(args.sleep)

    count = write_jsonl(output_path, output_rows)
    manifest = {
        "dataset": "fnspid_subset",
        "variant": args.variant,
        "mode": args.mode,
        "input": str(input_path),
        "output": str(output_path),
        "cache_dir": str(cache_dir),
        "base_url": base_url,
        "model": model,
        "thinking_type": args.thinking_type,
        "records_seen": min(len(records), args.limit) if args.limit is not None else len(records),
        "records_written": count,
        "generated": generated,
        "reused": reused,
        "failed": len(failures),
        "failures": failures[:10],
    }
    write_json(cache_dir / "manifest.json", manifest)
    write_json(output_path.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
