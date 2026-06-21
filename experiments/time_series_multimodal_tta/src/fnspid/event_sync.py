from __future__ import annotations

from collections import defaultdict
from typing import Any

try:
    from .common import compact_text
except ImportError:
    from common import compact_text


EVENT_TIMELINE_SCHEMA_VERSION = "fnspid_event_timeline_v1"

EVENT_TYPES = (
    "no_event",
    "earnings",
    "guidance",
    "analyst_rating",
    "product",
    "regulatory",
    "legal",
    "ma",
    "management",
    "macro",
    "sector",
    "price_action",
    "supply_chain",
    "other",
)
DIRECTION_HINTS = ("down", "stable", "up", "mixed", "unknown")
POLARITIES = ("negative", "neutral", "positive", "mixed", "unknown")
HORIZONS = ("intraday", "next_day", "short_term", "long_term", "unknown")
TICKER_SPECIFICITIES = ("ticker_specific", "peer_or_supplier", "sector", "macro", "unknown")
RELEVANCE_LEVELS = ("none", "low", "medium", "high")
CONFIDENCE_LEVELS = ("low", "medium", "high")
EVIDENCE_SOURCES = ("none", "article", "summary", "title", "search_article", "unknown")

RELEVANCE_SCORE = {"none": 0, "low": 1, "medium": 2, "high": 3}
CONFIDENCE_SCORE = {"low": 0, "medium": 1, "high": 2}
SPECIFICITY_SCORE = {"unknown": 0, "macro": 1, "sector": 2, "peer_or_supplier": 3, "ticker_specific": 4}


def normalize_enum(value: Any, allowed: tuple[str, ...], default: str) -> str:
    text = str(value or "").strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "neutral": "stable" if "stable" in allowed else "neutral",
        "nonevent": "no_event",
        "noevent": "no_event",
        "m&a": "ma",
        "supply-chain": "supply_chain",
        "price action": "price_action",
        "company": "ticker_specific",
        "ticker": "ticker_specific",
        "article_url": "article",
        "title_fallback": "title",
    }
    text = aliases.get(text, text)
    return text if text in allowed else default


def direction_to_polarity(direction: str) -> str:
    if direction == "up":
        return "positive"
    if direction == "down":
        return "negative"
    if direction == "stable":
        return "neutral"
    if direction == "mixed":
        return "mixed"
    return "unknown"


def build_news_lookup(record: dict[str, Any], selected_news: list[dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for source in (record.get("news_texts", []), selected_news or [], record.get("enriched_news_texts", [])):
        if not isinstance(source, list):
            continue
        for idx, item in enumerate(source, start=1):
            if not isinstance(item, dict):
                continue
            news_id = str(item.get("news_id") or f"candidate_{idx}")
            lookup[news_id] = {**lookup.get(news_id, {}), **item, "news_id": news_id}
    return lookup


def no_event(date: str) -> dict[str, Any]:
    return {
        "news_id": "",
        "event_date": date,
        "event_type": "no_event",
        "affected_entity": "",
        "ticker_specificity": "unknown",
        "direction_hint": "unknown",
        "polarity": "unknown",
        "horizon": "unknown",
        "relevance": "none",
        "confidence": "low",
        "evidence_source": "none",
        "rationale": "No selected event aligned to this market day.",
    }


def event_score(event: dict[str, Any]) -> tuple[int, int, int]:
    return (
        RELEVANCE_SCORE.get(str(event.get("relevance", "none")), 0),
        CONFIDENCE_SCORE.get(str(event.get("confidence", "low")), 0),
        SPECIFICITY_SCORE.get(str(event.get("ticker_specificity", "unknown")), 0),
    )


def normalize_event(event: dict[str, Any], date: str, lookup: dict[str, dict[str, Any]]) -> dict[str, Any]:
    news_id = str(event.get("news_id", ""))
    news = lookup.get(news_id, {})
    direction = normalize_enum(event.get("direction_hint"), DIRECTION_HINTS, "unknown")
    source = normalize_enum(event.get("evidence_source"), EVIDENCE_SOURCES, "unknown")
    if source == "unknown":
        source = normalize_enum(news.get("enriched_text_source") or news.get("text_source"), EVIDENCE_SOURCES, "unknown")
    return {
        "news_id": news_id,
        "event_date": date,
        "event_type": normalize_enum(event.get("event_type"), EVENT_TYPES, "other"),
        "affected_entity": compact_text(str(event.get("affected_entity", "")), max_chars=120),
        "ticker_specificity": normalize_enum(event.get("ticker_specificity"), TICKER_SPECIFICITIES, "unknown"),
        "direction_hint": direction,
        "polarity": direction_to_polarity(direction),
        "horizon": normalize_enum(event.get("horizon"), HORIZONS, "unknown"),
        "relevance": normalize_enum(event.get("relevance"), RELEVANCE_LEVELS, "low"),
        "confidence": normalize_enum(event.get("confidence"), CONFIDENCE_LEVELS, "low"),
        "evidence_source": source,
        "rationale": compact_text(str(event.get("rationale", "")), max_chars=260),
    }


def event_date(event: dict[str, Any], lookup: dict[str, dict[str, Any]]) -> str:
    explicit = str(event.get("event_date") or "").strip()[:10]
    if explicit:
        return explicit
    news = lookup.get(str(event.get("news_id", "")), {})
    return str(news.get("publish_date") or news.get("date") or "").strip()[:10]


def price_dates(record: dict[str, Any]) -> list[str]:
    return [str(row.get("date", "")).strip()[:10] for row in record.get("x_price", []) if row.get("date")]


def build_event_timeline(
    record: dict[str, Any],
    selected_news: list[dict[str, Any]] | None = None,
    event_payload: dict[str, Any] | None = None,
    max_events_per_day: int = 3,
) -> dict[str, Any]:
    dates = price_dates(record)
    date_set = set(dates)
    lookup = build_news_lookup(record, selected_news=selected_news)
    events_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    payload = event_payload if isinstance(event_payload, dict) else record.get("event_evidence", {})
    raw_events = payload.get("events", []) if isinstance(payload, dict) else []
    if not isinstance(raw_events, list):
        raw_events = []

    for raw_event in raw_events:
        if not isinstance(raw_event, dict):
            continue
        date = event_date(raw_event, lookup)
        if not date or date not in date_set:
            continue
        events_by_date[date].append(normalize_event(raw_event, date=date, lookup=lookup))

    days = []
    for date in dates:
        events = sorted(events_by_date.get(date, []), key=event_score, reverse=True)
        dominant = events[0] if events else no_event(date)
        days.append(
            {
                "date": date,
                "event_count": len(events),
                "dominant": dominant,
                "events": events[:max_events_per_day],
            }
        )

    return {
        "schema_version": EVENT_TIMELINE_SCHEMA_VERSION,
        "sample_id": str(record.get("sample_id", "")),
        "ticker": str(record.get("ticker", "")),
        "prediction_date": str(record.get("prediction_date", "")),
        "window_start": dates[0] if dates else "",
        "window_end": dates[-1] if dates else "",
        "alignment": "x_price_market_day",
        "days": days,
    }
