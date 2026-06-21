from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from llm_evidence_client import OpenAICompatibleLLMClient, load_env_files

try:
    from .common import REPO_ROOT, compact_text, date_to_ordinal
    from .react_news_tools import default_search_query
except ImportError:
    from common import REPO_ROOT, compact_text, date_to_ordinal
    from react_news_tools import default_search_query


TITLE_SELECTION_SCHEMA_VERSION = "fnspid_title_select_v1"
EVENT_EVIDENCE_SCHEMA_VERSION = "fnspid_event_evidence_v1"
DATASET_NAME = "fnspid_subset"
TASK_NAME = "next_day_stock_direction"

RELEVANCE_LEVELS = {"none", "low", "medium", "high"}
CONFIDENCE_LEVELS = {"low", "medium", "high"}
DIRECTION_HINTS = {"down", "stable", "up", "mixed", "unknown"}
HORIZONS = {"intraday", "next_day", "short_term", "long_term", "unknown"}
TICKER_SPECIFICITIES = {"ticker_specific", "peer_or_supplier", "sector", "macro", "unknown"}
EVENT_TYPES = {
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
}

COMPANY_ALIASES = {
    "AAPL": ("apple", "iphone", "ipad", "mac", "foxconn"),
    "AMZN": ("amazon", "aws", "prime", "bezos"),
    "GOOG": ("google", "alphabet", "youtube", "android", "waymo"),
    "GOOGL": ("google", "alphabet", "youtube", "android", "waymo"),
    "JPM": ("jpmorgan", "jp morgan", "chase", "jamie dimon"),
    "LLY": ("eli lilly", "lilly", "mounjaro", "zepbound"),
    "MSFT": ("microsoft", "azure", "windows", "xbox", "openai"),
    "NVDA": ("nvidia", "gpu", "cuda", "h100", "blackwell"),
    "TSLA": ("tesla", "elon musk", "model 3", "model y", "cybertruck"),
    "XOM": ("exxon", "exxonmobil", "mobil", "permian"),
}
NOISY_TITLE_PATTERNS = (
    "52-week high",
    "52-week low",
    "biggest movers",
    "stocks that hit",
    "shares of some",
    "trading higher",
    "trading lower",
    "market volatility",
    "sector is mixed",
    "why shares",
)


def slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "model"


def load_default_env_files() -> list[Path]:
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
    return load_env_files(env_candidates)


def build_client_from_args(args: Any) -> OpenAICompatibleLLMClient:
    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = args.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    extra_payload = {}
    thinking_type = getattr(args, "thinking_type", "disabled")
    if thinking_type:
        extra_payload["thinking"] = {"type": thinking_type}
    return OpenAICompatibleLLMClient(
        base_url=base_url,
        model=model,
        api_key=getattr(args, "api_key", None),
        api_key_env=getattr(args, "api_key_env", "OPENAI_API_KEY"),
        timeout=getattr(args, "timeout", 120.0),
        temperature=getattr(args, "temperature", 0.0),
        max_tokens=getattr(args, "max_tokens", 1200),
        top_p=getattr(args, "top_p", 1.0),
        extra_payload=extra_payload,
    )


def json_call_with_repair(
    client: OpenAICompatibleLLMClient,
    messages: list[dict[str, str]],
    parser: Callable[[dict[str, Any]], Any],
    retries: int,
    seed: int,
    repair_instruction: str,
) -> Any:
    last_errors: list[str] = []
    last_raw: dict[str, Any] | None = None
    active_messages = messages
    for attempt in range(retries + 1):
        raw = client.chat_json(active_messages, response_format={"type": "json_object"}, seed=seed + attempt)
        last_raw = raw
        try:
            return parser(raw)
        except Exception as exc:
            last_errors = [str(exc)]
            active_messages = [
                {
                    "role": "system",
                    "content": "Repair the JSON. Return exactly one valid JSON object.",
                },
                {
                    "role": "user",
                    "content": (
                        f"{repair_instruction}\n"
                        f"Errors: {last_errors}\n\n"
                        f"Previous JSON:\n{json.dumps(raw, ensure_ascii=True, indent=2, sort_keys=True)}"
                    ),
                },
            ]
    raise ValueError(
        f"LLM JSON repair failed: {last_errors}; "
        f"last_raw={json.dumps(last_raw, ensure_ascii=True) if last_raw is not None else '<none>'}"
    )


def title_candidates(record: dict[str, Any], max_candidates: int) -> list[dict[str, Any]]:
    rows = []
    for idx, news in enumerate(record.get("news_texts", [])[:max_candidates], start=1):
        title = compact_text(str(news.get("title", "")), max_chars=500)
        text = compact_text(str(news.get("text", "")), max_chars=700)
        if not title and not text:
            continue
        rows.append(
            {
                "candidate_id": idx,
                "news_id": str(news.get("news_id") or f"candidate_{idx}"),
                "publish_date": news.get("publish_date", ""),
                "source": news.get("source", ""),
                "title": title,
                "text_excerpt": text,
                "text_source": news.get("text_source", ""),
                "url": news.get("url", ""),
            }
        )
    return rows


def title_relevance_score(record: dict[str, Any], candidate: dict[str, Any]) -> float:
    ticker = str(record.get("ticker", "")).upper()
    aliases = COMPANY_ALIASES.get(ticker, ())
    title = str(candidate.get("title", ""))
    text = f"{title} {candidate.get('text_excerpt', '')}".lower()
    score = 0.0
    if re.search(rf"\b{re.escape(ticker.lower())}\b", text):
        score += 3.0
    for alias in aliases:
        if alias in text:
            score += 2.0
    if candidate.get("url"):
        score += 0.4
    if candidate.get("text_source") == "article":
        score += 1.0
    elif candidate.get("text_source") == "summary":
        score += 0.6
    if any(pattern in text for pattern in NOISY_TITLE_PATTERNS):
        score -= 1.5
    if any(term in text for term in ("earnings", "guidance", "revenue", "profit", "fda", "sec", "lawsuit", "deal")):
        score += 1.2
    publish_date = candidate.get("publish_date")
    prediction_date = record.get("prediction_date")
    try:
        if publish_date and prediction_date:
            lag = max(date_to_ordinal(str(prediction_date)) - date_to_ordinal(str(publish_date)), 0)
            score += max(0.0, 1.0 - 0.15 * lag)
    except Exception:
        pass
    return score


def deterministic_title_selection(
    record: dict[str, Any],
    top_k: int,
    max_candidates: int,
) -> dict[str, Any]:
    candidates = title_candidates(record, max_candidates=max_candidates)
    scored = []
    for candidate in candidates:
        score = title_relevance_score(record, candidate)
        scored.append((score, candidate))
    scored.sort(key=lambda item: (item[0], item[1].get("publish_date", ""), item[1].get("candidate_id", 0)), reverse=True)
    selected = []
    dropped = []
    for rank, (score, candidate) in enumerate(scored, start=1):
        row = {
            "news_id": candidate["news_id"],
            "candidate_id": candidate["candidate_id"],
            "rank": rank,
            "relevance": "high" if score >= 3.0 else "medium" if score >= 1.0 else "low",
            "reason": compact_text(f"deterministic title score={score:.3f}", max_chars=240),
            "should_search": True,
            "search_query": default_search_query(
                str(record.get("ticker", "")),
                candidate.get("title", ""),
                candidate.get("source", ""),
                candidate.get("publish_date", ""),
            ),
        }
        if len(selected) < top_k:
            selected.append(row)
        else:
            dropped.append({**row, "reason": "outside deterministic top_k"})
    return {
        "schema_version": TITLE_SELECTION_SCHEMA_VERSION,
        "sample_id": str(record.get("sample_id", "")),
        "ticker": str(record.get("ticker", "")),
        "prediction_date": str(record.get("prediction_date", "")),
        "method": "deterministic",
        "selected": selected,
        "dropped": dropped,
    }


def build_title_selection_messages(
    record: dict[str, Any],
    top_k: int,
    max_candidates: int,
) -> list[dict[str, str]]:
    candidates = title_candidates(record, max_candidates=max_candidates)
    system = (
        "You are a strict financial news triage module. Return only one JSON object. "
        "Do not browse. Choose news titles that are most likely to contain useful event evidence."
    )
    user = "\n".join(
        [
            "Task: select the top-k candidate news items to enrich before next-day stock-direction evidence extraction.",
            f"schema_version: {TITLE_SELECTION_SCHEMA_VERSION}",
            "Important rules:",
            "- Use only title/date/source/url/text_source. Do not use the ground-truth label or next_return.",
            "- Prefer ticker-specific business events over broad market, sector-only, watchlist, or price-action-only titles.",
            "- Price target, analyst action, earnings, guidance, regulation, legal, product, management, supply-chain, and M&A titles are useful.",
            "- For each selected item, provide a web search query that can recover the article body if the local text is title-only.",
            "",
            "Return this JSON shape:",
            "{",
            f'  "schema_version": "{TITLE_SELECTION_SCHEMA_VERSION}",',
            '  "sample_id": "<sample_id>",',
            '  "selected": [',
            '    {"news_id": "<id>", "rank": 1, "relevance": "low|medium|high", "reason": "<short>", "should_search": true, "search_query": "<query>"}',
            "  ],",
            '  "dropped": [{"news_id": "<id>", "reason": "<short>"}]',
            "}",
            "",
            "Input metadata:",
            json.dumps(
                {
                    "sample_id": record.get("sample_id"),
                    "ticker": record.get("ticker"),
                    "prediction_date": record.get("prediction_date"),
                    "top_k": top_k,
                },
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            ),
            "",
            "Candidates:",
            json.dumps(candidates, ensure_ascii=True, indent=2, sort_keys=True),
        ]
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_title_selection(raw: dict[str, Any], record: dict[str, Any], top_k: int, max_candidates: int) -> dict[str, Any]:
    candidates = title_candidates(record, max_candidates=max_candidates)
    by_id = {str(item["news_id"]): item for item in candidates}
    selected_raw = raw.get("selected", [])
    if not isinstance(selected_raw, list):
        selected_raw = []
    selected = []
    seen: set[str] = set()
    for item in selected_raw:
        if not isinstance(item, dict):
            continue
        news_id = str(item.get("news_id", ""))
        if news_id not in by_id or news_id in seen:
            continue
        candidate = by_id[news_id]
        seen.add(news_id)
        try:
            rank = int(item.get("rank") or len(selected) + 1)
        except (TypeError, ValueError):
            rank = len(selected) + 1
        selected.append(
            {
                "news_id": news_id,
                "candidate_id": candidate["candidate_id"],
                "rank": rank,
                "relevance": normalize_enum(item.get("relevance"), RELEVANCE_LEVELS, default="medium"),
                "reason": compact_text(str(item.get("reason", "")), max_chars=240),
                "should_search": bool(item.get("should_search", True)),
                "search_query": compact_text(
                    str(item.get("search_query") or default_search_query(
                        str(record.get("ticker", "")),
                        candidate.get("title", ""),
                        candidate.get("source", ""),
                        candidate.get("publish_date", ""),
                    )),
                    max_chars=500,
                ),
            }
        )
        if len(selected) >= top_k:
            break

    if len(selected) < min(top_k, len(candidates)):
        fallback = deterministic_title_selection(record, top_k=top_k, max_candidates=max_candidates)["selected"]
        for item in fallback:
            if item["news_id"] not in seen:
                selected.append(item)
                seen.add(item["news_id"])
            if len(selected) >= top_k:
                break
    if not selected and candidates:
        raise ValueError("title selection produced no valid selected items")

    dropped_raw = raw.get("dropped", [])
    dropped = []
    if isinstance(dropped_raw, list):
        for item in dropped_raw[: max(0, len(candidates) - len(selected))]:
            if isinstance(item, dict):
                dropped.append(
                    {
                        "news_id": str(item.get("news_id", "")),
                        "reason": compact_text(str(item.get("reason", "")), max_chars=180),
                    }
                )
    return {
        "schema_version": TITLE_SELECTION_SCHEMA_VERSION,
        "sample_id": str(record.get("sample_id", "")),
        "ticker": str(record.get("ticker", "")),
        "prediction_date": str(record.get("prediction_date", "")),
        "method": "llm",
        "selected": sorted(selected, key=lambda item: item["rank"])[:top_k],
        "dropped": dropped,
    }


def normalize_enum(value: Any, allowed: set[str], default: str) -> str:
    text = str(value or "").strip().lower().replace(" ", "_")
    aliases = {
        "med": "medium",
        "moderate": "medium",
        "neutral": "stable",
        "unclear": "unknown",
        "company": "ticker_specific",
        "ticker": "ticker_specific",
        "supply-chain": "supply_chain",
        "price action": "price_action",
    }
    text = aliases.get(text, text)
    return text if text in allowed else default


def build_event_extraction_messages(
    record: dict[str, Any],
    selected_news: list[dict[str, Any]],
    derived_signals: dict[str, float],
    max_article_chars: int,
) -> list[dict[str, str]]:
    news_payload = []
    for item in selected_news:
        news_payload.append(
            {
                "news_id": item.get("news_id", ""),
                "publish_date": item.get("publish_date", ""),
                "source": item.get("source", ""),
                "title": compact_text(str(item.get("title", "")), max_chars=500),
                "local_text_source": item.get("text_source", ""),
                "enriched_text_source": item.get("enriched_text_source", ""),
                "url": item.get("url", ""),
                "enriched_url": item.get("enriched_url", ""),
                "selected_reason": item.get("selected_reason", ""),
                "article_excerpt": compact_text(
                    str(item.get("enriched_text") or item.get("text") or item.get("title", "")),
                    max_chars=max_article_chars,
                ),
            }
        )
    system = (
        "You are a modular financial event-analysis component for a ReAct-style forecasting pipeline. "
        "Return only one JSON object. Use the tool-provided article excerpts when present, and be conservative."
    )
    user = "\n".join(
        [
            "Task: convert selected/enriched financial news into event evidence and a compact evidence_state.",
            f"schema_version: {EVENT_EVIDENCE_SCHEMA_VERSION}",
            f"dataset: {DATASET_NAME}",
            f"task: {TASK_NAME}",
            "",
            "Do not use the ground-truth label, next_return, or information after prediction_date.",
            "Treat title-only evidence as weak unless the title itself states a concrete ticker-specific event.",
            "Downgrade broad-market, sector-only, watchlist, and price-action-only items.",
            "",
            "Return this JSON shape:",
            "{",
            f'  "schema_version": "{EVENT_EVIDENCE_SCHEMA_VERSION}",',
            f'  "dataset": "{DATASET_NAME}",',
            '  "sample_id": "<sample_id>",',
            '  "events": [',
            "    {",
            '      "news_id": "<id>",',
            '      "event_type": "earnings|guidance|analyst_rating|product|regulatory|legal|ma|management|macro|sector|price_action|supply_chain|other",',
            '      "affected_entity": "<company/sector/entity>",',
            '      "ticker_specificity": "ticker_specific|peer_or_supplier|sector|macro|unknown",',
            '      "direction_hint": "down|stable|up|mixed|unknown",',
            '      "horizon": "intraday|next_day|short_term|long_term|unknown",',
            '      "relevance": "none|low|medium|high",',
            '      "confidence": "low|medium|high",',
            '      "evidence_source": "article|summary|title|search_article|unknown",',
            '      "rationale": "<short auditable reason>"',
            "    }",
            "  ],",
            '  "evidence_state": {',
            '    "schema_version": "fnspid_llm_v1",',
            f'    "dataset": "{DATASET_NAME}",',
            '    "sample_id": "<sample_id>",',
            f'    "task": "{TASK_NAME}",',
            '    "evidence": [',
            '      {"feature": "price_momentum_20d", "level": "low|mid|high", "trend": "falling|stable|rising", "support": "down|stable|up", "strength": "low|medium|high", "value": 0.0, "rationale": "<short>"},',
            '      {"feature": "price_momentum_5d", "level": "low|mid|high", "trend": "falling|stable|rising", "support": "down|stable|up", "strength": "low|medium|high", "value": 0.0, "rationale": "<short>"},',
            '      {"feature": "volatility_5d", "level": "low|mid|high", "trend": "falling|stable|rising", "support": "down|stable|up", "strength": "low|medium|high", "value": 0.0, "rationale": "<short>"},',
            '      {"feature": "volume_zscore_20d", "level": "low|mid|high", "trend": "falling|stable|rising", "support": "down|stable|up", "strength": "low|medium|high", "value": 0.0, "rationale": "<short>"},',
            '      {"feature": "news_attention", "level": "low|mid|high", "trend": "falling|stable|rising", "support": "down|stable|up", "strength": "low|medium|high", "value": 0.0, "rationale": "<short>"}',
            "    ],",
            '    "counter_evidence": [],',
            '    "uncertainty": "low|medium|high"',
            "  }",
            "}",
            "",
            "Input metadata:",
            json.dumps(
                {
                    "sample_id": record.get("sample_id"),
                    "ticker": record.get("ticker"),
                    "prediction_date": record.get("prediction_date"),
                },
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            ),
            "",
            "Derived numeric signals available to the evidence_state:",
            json.dumps(derived_signals, ensure_ascii=True, sort_keys=True),
            "",
            "Selected/enriched news:",
            json.dumps(news_payload, ensure_ascii=True, indent=2, sort_keys=True),
        ]
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def normalize_event_payload(raw: dict[str, Any], record: dict[str, Any], selected_news: list[dict[str, Any]]) -> dict[str, Any]:
    selected_ids = {str(item.get("news_id", "")) for item in selected_news}
    raw_events = raw.get("events", [])
    if not isinstance(raw_events, list):
        raw_events = []
    events = []
    for item in raw_events:
        if not isinstance(item, dict):
            continue
        news_id = str(item.get("news_id", ""))
        if news_id not in selected_ids:
            continue
        events.append(
            {
                "news_id": news_id,
                "event_type": normalize_enum(item.get("event_type"), EVENT_TYPES, default="other"),
                "affected_entity": compact_text(str(item.get("affected_entity", "")), max_chars=120),
                "ticker_specificity": normalize_enum(item.get("ticker_specificity"), TICKER_SPECIFICITIES, default="unknown"),
                "direction_hint": normalize_enum(item.get("direction_hint"), DIRECTION_HINTS, default="unknown"),
                "horizon": normalize_enum(item.get("horizon"), HORIZONS, default="unknown"),
                "relevance": normalize_enum(item.get("relevance"), RELEVANCE_LEVELS, default="low"),
                "confidence": normalize_enum(item.get("confidence"), CONFIDENCE_LEVELS, default="low"),
                "evidence_source": normalize_enum(
                    item.get("evidence_source"),
                    {"article", "summary", "title", "search_article", "unknown"},
                    default="unknown",
                ),
                "rationale": compact_text(str(item.get("rationale", "")), max_chars=260),
            }
        )
    if not events and selected_news:
        for item in selected_news:
            events.append(
                {
                    "news_id": str(item.get("news_id", "")),
                    "event_type": "other",
                    "affected_entity": str(record.get("ticker", "")),
                    "ticker_specificity": "unknown",
                    "direction_hint": "unknown",
                    "horizon": "unknown",
                    "relevance": "low",
                    "confidence": "low",
                    "evidence_source": "title",
                    "rationale": "fallback low-confidence event because the model did not return a valid event",
                }
            )
    return {
        "schema_version": EVENT_EVIDENCE_SCHEMA_VERSION,
        "dataset": DATASET_NAME,
        "sample_id": str(record.get("sample_id", "")),
        "generated_at": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        "events": events,
    }


def event_context_text(record: dict[str, Any], max_chars: int = 5000) -> str:
    event_payload = record.get("event_evidence")
    enriched = record.get("enriched_news_texts")
    lines = []
    if isinstance(event_payload, dict):
        lines.append("event_evidence:")
        for event in event_payload.get("events", [])[:10]:
            if not isinstance(event, dict):
                continue
            lines.append(
                "  "
                + json.dumps(
                    {
                        "news_id": event.get("news_id", ""),
                        "event_type": event.get("event_type", ""),
                        "ticker_specificity": event.get("ticker_specificity", ""),
                        "direction_hint": event.get("direction_hint", ""),
                        "relevance": event.get("relevance", ""),
                        "confidence": event.get("confidence", ""),
                        "rationale": event.get("rationale", ""),
                    },
                    ensure_ascii=True,
                    sort_keys=True,
                )
            )
    if isinstance(enriched, list):
        lines.append("react_selected_news:")
        for item in enriched[:10]:
            if not isinstance(item, dict):
                continue
            lines.append(
                "  "
                + json.dumps(
                    {
                        "news_id": item.get("news_id", ""),
                        "title": compact_text(str(item.get("title", "")), max_chars=220),
                        "enriched_text_source": item.get("enriched_text_source", ""),
                        "enriched_url": item.get("enriched_url", ""),
                        "excerpt": compact_text(
                            str(item.get("enriched_text") or item.get("text") or ""),
                            max_chars=360,
                        ),
                    },
                    ensure_ascii=True,
                    sort_keys=True,
                )
            )
    return compact_text("\n".join(lines), max_chars=max_chars) if lines else ""
