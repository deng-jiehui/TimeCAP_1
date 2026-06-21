from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from .common import OUTPUT_ROOT, REPO_ROOT, compact_text, read_jsonl, write_json, write_jsonl
    from .event_sync import build_event_timeline
    from .generate_llm_evidence import normalize_state, price_signals, validate_state
    from .llm_modules import (
        build_client_from_args,
        build_event_extraction_messages,
        build_title_selection_messages,
        deterministic_title_selection,
        json_call_with_repair,
        load_default_env_files,
        normalize_event_payload,
        parse_title_selection,
        slugify,
        title_candidates,
    )
    from .react_news_tools import DEFAULT_TOOL_CACHE_ROOT, default_search_query, extract_article_text, fetch_url, search_web, validate_search_article
    from .reflect_llm_evidence import generate_reflection
except ImportError:
    from common import OUTPUT_ROOT, REPO_ROOT, compact_text, read_jsonl, write_json, write_jsonl
    from event_sync import build_event_timeline
    from generate_llm_evidence import normalize_state, price_signals, validate_state
    from llm_modules import (
        build_client_from_args,
        build_event_extraction_messages,
        build_title_selection_messages,
        deterministic_title_selection,
        json_call_with_repair,
        load_default_env_files,
        normalize_event_payload,
        parse_title_selection,
        slugify,
        title_candidates,
    )
    from react_news_tools import DEFAULT_TOOL_CACHE_ROOT, default_search_query, extract_article_text, fetch_url, search_web, validate_search_article
    from reflect_llm_evidence import generate_reflection


DEFAULT_INPUT = OUTPUT_ROOT / "fnspid_strict_v2_raw.jsonl"
DEFAULT_OUTPUT = OUTPUT_ROOT / "fnspid_strict_v2_react_events.jsonl"
DEFAULT_CACHE_ROOT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "cache"
    / "fnspid_llm_react"
)
REACT_TRACE_SCHEMA_VERSION = "fnspid_react_trace_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate modular ReAct-style FNSPID evidence: title top-k, web tools, event extraction, optional reflection."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--cache_root", default=str(DEFAULT_CACHE_ROOT))
    parser.add_argument("--tool_cache_root", default=str(DEFAULT_TOOL_CACHE_ROOT))
    parser.add_argument("--variant", default="fnspid_react_v1")
    parser.add_argument("--mode", choices=["online", "cached", "refresh"], default="online")
    parser.add_argument("--selection_mode", choices=["llm", "deterministic", "all"], default="llm")
    parser.add_argument("--tool_mode", choices=["disabled", "cached", "online", "refresh"], default="online")
    parser.add_argument("--reflection_mode", choices=["none", "cached", "online", "refresh"], default="none")
    parser.add_argument(
        "--news_cutoff",
        choices=["previous_day", "include_same_day"],
        default="previous_day",
        help="previous_day excludes same-date FNSPID news because date-only timestamps make intraday ordering ambiguous.",
    )
    parser.add_argument("--dry_run", action="store_true", default=False)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--continue_on_error", action="store_true", default=False)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--title_top_k", type=int, default=3)
    parser.add_argument("--max_news_candidates", type=int, default=8)
    parser.add_argument("--search_top_k", type=int, default=5)
    parser.add_argument("--fetch_top_k", type=int, default=2)
    parser.add_argument("--min_article_chars", type=int, default=300)
    parser.add_argument("--max_article_chars", type=int, default=5000)
    parser.add_argument("--max_news_chars", type=int, default=1200)
    parser.add_argument("--max_price_rows", type=int, default=20)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=1800)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--thinking_type", choices=["enabled", "disabled"], default="disabled")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def read_cached(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_cached(path: Path, payload: dict[str, Any]) -> None:
    write_json(path, payload)


def cache_or_generate(
    cache_path: Path,
    mode: str,
    generator,
    missing_message: str,
) -> tuple[dict[str, Any], bool]:
    cached = read_cached(cache_path)
    if mode != "refresh" and cached is not None:
        return cached, True
    if mode == "cached":
        raise FileNotFoundError(f"{missing_message}: {cache_path}")
    payload = generator()
    save_cached(cache_path, payload)
    return payload, False


def cache_or_generate_any(
    cache_path: Path,
    aliases: list[Path],
    mode: str,
    generator,
    missing_message: str,
) -> tuple[dict[str, Any], bool]:
    checked = [cache_path, *aliases]
    if mode != "refresh":
        for candidate in checked:
            cached = read_cached(candidate)
            if cached is not None:
                if candidate != cache_path:
                    save_cached(cache_path, cached)
                return cached, True
    if mode == "cached":
        checked_text = ", ".join(str(candidate) for candidate in checked)
        raise FileNotFoundError(f"{missing_message}. checked: {checked_text}")
    payload = generator()
    save_cached(cache_path, payload)
    return payload, False


def cache_scope(args: argparse.Namespace, stage: str) -> str:
    if stage == "title_selection":
        return f"{args.selection_mode}_k{args.title_top_k}_cand{args.max_news_candidates}"
    if stage == "event_extraction":
        return (
            f"k{args.title_top_k}_cand{args.max_news_candidates}_"
            f"tool{args.tool_mode}_search{args.search_top_k}_fetch{args.fetch_top_k}_"
            f"min{args.min_article_chars}_max{args.max_article_chars}"
        )
    if stage == "reflection":
        return f"react_reflect_news{args.max_news_chars}_price{args.max_price_rows}"
    return "default"


def payload_digest(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=True, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:12]


def event_prompt_cache_payload(
    record: dict[str, Any],
    selected_news: list[dict[str, Any]],
    derived_signals: dict[str, float],
    args: argparse.Namespace,
) -> dict[str, Any]:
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
                    max_chars=args.max_article_chars,
                ),
            }
        )
    return {
        "schema_version": "event_extraction_cache_v2",
        "sample_id": record.get("sample_id", ""),
        "ticker": record.get("ticker", ""),
        "prediction_date": record.get("prediction_date", ""),
        "derived_signals": derived_signals,
        "max_article_chars": args.max_article_chars,
        "selected_news": news_payload,
    }


def legacy_event_cache_payload(selected_news: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "news_id": item.get("news_id", ""),
            "title": item.get("title", ""),
            "enriched_text_source": item.get("enriched_text_source", ""),
            "enriched_url": item.get("enriched_url", ""),
            "enriched_text": item.get("enriched_text", ""),
        }
        for item in selected_news
    ]


def all_title_selection(record: dict[str, Any], top_k: int, max_candidates: int) -> dict[str, Any]:
    candidates = title_candidates(record, max_candidates=max_candidates)
    selected = []
    for rank, candidate in enumerate(candidates[:top_k], start=1):
        selected.append(
            {
                "news_id": candidate["news_id"],
                "candidate_id": candidate["candidate_id"],
                "rank": rank,
                "relevance": "medium",
                "reason": "kept by selection_mode=all; no LLM title triage",
                "should_search": True,
                "search_query": default_search_query(
                    str(record.get("ticker", "")),
                    candidate.get("title", ""),
                    candidate.get("source", ""),
                    candidate.get("publish_date", ""),
                ),
            }
        )
    return {
        "schema_version": "fnspid_title_select_v1",
        "sample_id": str(record.get("sample_id", "")),
        "ticker": str(record.get("ticker", "")),
        "prediction_date": str(record.get("prediction_date", "")),
        "method": "all",
        "selected": selected,
        "dropped": [],
    }


def news_by_id(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    output = {}
    for idx, news in enumerate(record.get("news_texts", []), start=1):
        news_id = str(news.get("news_id") or f"candidate_{idx}")
        output[news_id] = dict(news, news_id=news_id)
    return output


def date_to_int(text: str) -> int:
    return int(str(text).replace("-", ""))


def filter_record_news(record: dict[str, Any], cutoff: str) -> dict[str, Any]:
    if cutoff == "include_same_day":
        return record
    prediction_date = date_to_int(str(record.get("prediction_date", "9999-99-99")))
    filtered = []
    for news in record.get("news_texts", []):
        try:
            publish_date = date_to_int(str(news.get("publish_date", "9999-99-99")))
        except ValueError:
            continue
        if publish_date < prediction_date:
            filtered.append(news)
    return {**record, "news_texts": filtered}


def fetch_and_extract(
    url: str,
    args: argparse.Namespace,
    tool_cache_root: Path,
) -> dict[str, Any]:
    fetched = fetch_url(
        url,
        cache_root=tool_cache_root,
        mode=args.tool_mode,
        timeout=args.timeout,
    )
    extracted = extract_article_text(
        fetched.get("text", ""),
        url=fetched.get("final_url") or url,
        max_chars=args.max_article_chars,
    )
    return {
        "url": url,
        "final_url": fetched.get("final_url") or url,
        "ok": bool(fetched.get("ok")) and bool(extracted.get("text")) and bool(extracted.get("usable")),
        "status": fetched.get("status", 0),
        "cache_status": fetched.get("cache_status", ""),
        "content_type": fetched.get("content_type", ""),
        "error": fetched.get("error", ""),
        "extracted": extracted,
    }


def enrich_news_item(
    record: dict[str, Any],
    news: dict[str, Any],
    selection: dict[str, Any],
    args: argparse.Namespace,
    tool_cache_root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    original_text = compact_text(str(news.get("text", "")), max_chars=args.max_article_chars)
    enriched = dict(news)
    enriched.update(
        {
            "selected_rank": selection.get("rank"),
            "selected_relevance": selection.get("relevance", ""),
            "selected_reason": selection.get("reason", ""),
            "search_query": selection.get("search_query", ""),
            "enriched_text": original_text,
            "enriched_text_source": news.get("text_source", "unknown") or "unknown",
            "enriched_url": news.get("url", ""),
            "article_chars": len(original_text),
        }
    )
    trace: list[dict[str, Any]] = []
    if args.tool_mode == "disabled" or not selection.get("should_search", True):
        return enriched, trace

    needs_enrichment = (
        str(news.get("text_source", "")) == "title_fallback"
        or len(original_text) < args.min_article_chars
    )
    if not needs_enrichment:
        return enriched, trace

    urls: list[str] = []
    seen_urls: set[str] = set()
    original_url = str(news.get("url", "")).strip()
    if original_url.startswith(("http://", "https://")):
        urls.append(original_url)
        seen_urls.add(original_url)

    best = {
        "text": original_text,
        "source": news.get("text_source", "unknown") or "unknown",
        "url": original_url,
        "chars": len(original_text),
    }
    fetches = 0

    for url in list(urls):
        if fetches >= args.fetch_top_k:
            break
        fetched = fetch_and_extract(url, args=args, tool_cache_root=tool_cache_root)
        fetches += 1
        extracted = fetched["extracted"]
        chars = int(extracted.get("text_chars") or 0)
        usable_chars = chars if extracted.get("usable") and chars >= args.min_article_chars else 0
        trace.append(
            {
                "tool": "fetch_url",
                "url": url,
                "final_url": fetched.get("final_url", ""),
                "ok": fetched.get("ok", False),
                "status": fetched.get("status", 0),
                "cache_status": fetched.get("cache_status", ""),
                "extracted_title": extracted.get("title", ""),
                "extracted_published_date": extracted.get("published_date", ""),
                "extracted_chars": chars,
                "usable": bool(extracted.get("usable")),
                "quality_flags": extracted.get("quality_flags", []),
                "error": fetched.get("error", ""),
            }
        )
        if usable_chars > best["chars"]:
            best = {
                "text": extracted.get("text", ""),
                "source": "article_url",
                "url": fetched.get("final_url") or url,
                "chars": usable_chars,
            }
        if usable_chars >= args.min_article_chars:
            break

    if best["chars"] < args.min_article_chars:
        query = str(selection.get("search_query") or "").strip()
        if query:
            searched = search_web(
                query,
                max_results=args.search_top_k,
                cache_root=tool_cache_root,
                mode=args.tool_mode,
                timeout=args.timeout,
            )
            trace.append(
                {
                    "tool": "search_web",
                    "query": query,
                    "ok": searched.get("ok", False),
                    "cache_status": searched.get("cache_status", ""),
                    "result_count": len(searched.get("results", [])),
                    "error": searched.get("error", ""),
                }
            )
            for result in searched.get("results", []):
                url = str(result.get("url", "")).strip()
                if url.startswith(("http://", "https://")) and url not in seen_urls:
                    urls.append(url)
                    seen_urls.add(url)

    for url in urls:
        if url == original_url:
            continue
        if fetches >= args.fetch_top_k:
            break
        fetched = fetch_and_extract(url, args=args, tool_cache_root=tool_cache_root)
        fetches += 1
        extracted = fetched["extracted"]
        chars = int(extracted.get("text_chars") or 0)
        date_title_ok, validation_flags, similarity = validate_search_article(
            record=record,
            news=news,
            result=next((item for item in searched.get("results", []) if item.get("url") == url), {}),
            extracted=extracted,
        )
        usable_chars = (
            chars
            if extracted.get("usable") and chars >= args.min_article_chars and date_title_ok
            else 0
        )
        trace.append(
            {
                "tool": "fetch_url",
                "url": url,
                "final_url": fetched.get("final_url", ""),
                "ok": fetched.get("ok", False),
                "status": fetched.get("status", 0),
                "cache_status": fetched.get("cache_status", ""),
                "extracted_title": extracted.get("title", ""),
                "extracted_published_date": extracted.get("published_date", ""),
                "extracted_chars": chars,
                "usable": bool(extracted.get("usable")) and date_title_ok,
                "title_similarity": round(similarity, 4),
                "quality_flags": list(extracted.get("quality_flags", [])) + validation_flags,
                "error": fetched.get("error", ""),
            }
        )
        if usable_chars > best["chars"]:
            best = {
                "text": extracted.get("text", ""),
                "source": "search_article",
                "url": fetched.get("final_url") or url,
                "chars": usable_chars,
            }
        if usable_chars >= args.min_article_chars:
            break

    enriched["enriched_text"] = compact_text(str(best["text"]), max_chars=args.max_article_chars)
    enriched["enriched_text_source"] = str(best["source"])
    enriched["enriched_url"] = str(best["url"])
    enriched["article_chars"] = int(best["chars"])
    return enriched, trace


def build_selected_news(
    record: dict[str, Any],
    selection: dict[str, Any],
    args: argparse.Namespace,
    tool_cache_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    lookup = news_by_id(record)
    selected_news = []
    tool_trace = []
    for item in selection.get("selected", []):
        news = lookup.get(str(item.get("news_id", "")))
        if not news:
            continue
        enriched, trace = enrich_news_item(record, news, item, args=args, tool_cache_root=tool_cache_root)
        selected_news.append(enriched)
        for call in trace:
            tool_trace.append({"news_id": news["news_id"], **call})
    return selected_news, tool_trace


def parse_event_and_state(
    raw: dict[str, Any],
    record: dict[str, Any],
    selected_news: list[dict[str, Any]],
) -> dict[str, Any]:
    event_payload = normalize_event_payload(raw, record=record, selected_news=selected_news)
    raw_state = raw.get("evidence_state")
    if not isinstance(raw_state, dict):
        raise ValueError("event extraction output missing evidence_state")
    state = normalize_state(raw_state, record)
    signals = price_signals(record)
    for item in state.get("evidence", []):
        feature = item.get("feature")
        if feature in signals:
            item["value"] = float(signals[feature])
    errors = validate_state(state)
    if errors:
        raise ValueError(f"invalid evidence_state from event extraction: {errors}")
    return {"event_evidence": event_payload, "evidence_state": state}


def title_selection_for_record(
    client,
    record: dict[str, Any],
    args: argparse.Namespace,
    cache_dir: Path,
    idx: int,
) -> tuple[dict[str, Any], bool]:
    if args.selection_mode == "all":
        return all_title_selection(record, top_k=args.title_top_k, max_candidates=args.max_news_candidates), False
    if args.selection_mode == "deterministic" or args.dry_run:
        return deterministic_title_selection(
            record,
            top_k=args.title_top_k,
            max_candidates=args.max_news_candidates,
        ), False

    sample_id = str(record["sample_id"])
    cache_path = cache_dir / "title_selection" / cache_scope(args, "title_selection") / f"{sample_id}.json"

    def generate() -> dict[str, Any]:
        if client is None:
            raise RuntimeError("LLM client is required for LLM title selection")
        messages = build_title_selection_messages(
            record,
            top_k=args.title_top_k,
            max_candidates=args.max_news_candidates,
        )
        return json_call_with_repair(
            client=client,
            messages=messages,
            parser=lambda raw: parse_title_selection(raw, record, args.title_top_k, args.max_news_candidates),
            retries=args.retries,
            seed=args.seed + idx,
            repair_instruction="Repair the title-selection JSON and keep only valid news_id values.",
        )

    return cache_or_generate(cache_path, args.mode, generate, "missing cached title selection")


def event_payload_for_record(
    client,
    record: dict[str, Any],
    selected_news: list[dict[str, Any]],
    args: argparse.Namespace,
    cache_dir: Path,
    idx: int,
) -> tuple[dict[str, Any], bool]:
    sample_id = str(record["sample_id"])
    signals = price_signals(record)
    event_input = event_prompt_cache_payload(record, selected_news, signals, args)
    legacy_event_input = legacy_event_cache_payload(selected_news)
    cache_path = (
        cache_dir
        / "event_extraction"
        / "content_v2"
        / f"{sample_id}_{payload_digest(event_input)}.json"
    )
    legacy_cache_path = (
        cache_dir
        / "event_extraction"
        / cache_scope(args, "event_extraction")
        / f"{sample_id}_{payload_digest(legacy_event_input)}.json"
    )

    def generate() -> dict[str, Any]:
        if client is None:
            raise RuntimeError("LLM client is required for event extraction")
        messages = build_event_extraction_messages(
            record,
            selected_news=selected_news,
            derived_signals=signals,
            max_article_chars=args.max_article_chars,
        )
        return json_call_with_repair(
            client=client,
            messages=messages,
            parser=lambda raw: parse_event_and_state(raw, record, selected_news),
            retries=args.retries,
            seed=args.seed + 10_000 + idx,
            repair_instruction="Repair the event-evidence JSON and evidence_state schema.",
        )

    return cache_or_generate_any(cache_path, [legacy_cache_path], args.mode, generate, "missing cached event extraction")


def reflection_for_record(
    client,
    row: dict[str, Any],
    args: argparse.Namespace,
    cache_dir: Path,
    idx: int,
) -> tuple[dict[str, Any], bool]:
    sample_id = str(row["sample_id"])
    reflection_input = {
        "schema_version": "reflection_cache_v2",
        "evidence_state": row.get("evidence_state"),
        "event_evidence": row.get("event_evidence"),
        "enriched_news_texts": row.get("enriched_news_texts"),
        "max_news_chars": args.max_news_chars,
        "max_price_rows": args.max_price_rows,
    }
    legacy_reflection_input = {
        "evidence_state": row.get("evidence_state"),
        "event_evidence": row.get("event_evidence"),
        "enriched_news_texts": row.get("enriched_news_texts"),
    }
    cache_path = (
        cache_dir
        / "reflection"
        / "content_v2"
        / f"{sample_id}_{payload_digest(reflection_input)}.json"
    )
    legacy_cache_path = (
        cache_dir
        / "reflection"
        / cache_scope(args, "reflection")
        / f"{sample_id}_{payload_digest(legacy_reflection_input)}.json"
    )

    def generate() -> dict[str, Any]:
        if client is None:
            raise RuntimeError("LLM client is required for reflection")
        reflected_state, reflection = generate_reflection(
            client=client,
            record=row,
            draft_state=row["evidence_state"],
            retries=args.retries,
            max_news_chars=args.max_news_chars,
            max_price_rows=args.max_price_rows,
            seed=args.seed + 20_000 + idx,
        )
        return {"evidence_state": reflected_state, "reflection": reflection}

    return cache_or_generate_any(cache_path, [legacy_cache_path], args.reflection_mode, generate, "missing cached reflection")


def main() -> None:
    load_default_env_files()
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    model = args.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    cache_dir = Path(args.cache_root) / args.variant / slugify(model)
    tool_cache_root = Path(args.tool_cache_root)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tool_cache_root.mkdir(parents=True, exist_ok=True)

    needs_client = (
        not args.dry_run
        and (
            (args.mode in {"online", "refresh"})
            or (args.reflection_mode in {"online", "refresh"})
        )
    )
    client = build_client_from_args(args) if needs_client else None

    records = list(read_jsonl(input_path))
    output_rows = []
    failures = []
    counters = Counter()
    generated = Counter()
    reused = Counter()

    for idx, record in enumerate(records):
        if args.limit is not None and idx >= args.limit:
            break
        sample_id = str(record["sample_id"])
        evidence_record = filter_record_news(record, args.news_cutoff)
        try:
            selection, selection_reused = title_selection_for_record(client, evidence_record, args, cache_dir, idx)
            selected_news, tool_trace = build_selected_news(evidence_record, selection, args, tool_cache_root)
            row = dict(record)
            row["enriched_news_texts"] = selected_news
            row["react_trace"] = {
                "schema_version": REACT_TRACE_SCHEMA_VERSION,
                "sample_id": sample_id,
                "selection_mode": args.selection_mode if not args.dry_run else "deterministic_dry_run",
                "tool_mode": args.tool_mode,
                "news_cutoff": args.news_cutoff,
                "title_selection": selection,
                "tool_trace": tool_trace,
            }
            if selection_reused:
                reused["title_selection"] += 1
            else:
                generated["title_selection"] += 1

            for item in selected_news:
                counters[f"source:{item.get('enriched_text_source', 'unknown')}"] += 1
            for call in tool_trace:
                counters[f"tool:{call.get('tool', 'unknown')}"] += 1
                if call.get("ok"):
                    counters[f"tool_ok:{call.get('tool', 'unknown')}"] += 1

            if not args.dry_run:
                event_result, event_reused = event_payload_for_record(client, evidence_record, selected_news, args, cache_dir, idx)
                row["event_evidence"] = event_result["event_evidence"]
                row["evidence_state"] = event_result["evidence_state"]
                row["event_timeline"] = build_event_timeline(
                    evidence_record,
                    selected_news=selected_news,
                    event_payload=row["event_evidence"],
                )
                if event_reused:
                    reused["event_extraction"] += 1
                else:
                    generated["event_extraction"] += 1

                if args.reflection_mode != "none":
                    reflected, reflection_reused = reflection_for_record(client, row, args, cache_dir, idx)
                    row["evidence_state_initial"] = row["evidence_state"]
                    row["evidence_state"] = reflected["evidence_state"]
                    row["reflection"] = reflected["reflection"]
                    if reflection_reused:
                        reused["reflection"] += 1
                    else:
                        generated["reflection"] += 1

            output_rows.append(row)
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
        "selection_mode": args.selection_mode,
        "tool_mode": args.tool_mode,
        "news_cutoff": args.news_cutoff,
        "reflection_mode": args.reflection_mode,
        "dry_run": args.dry_run,
        "input": str(input_path),
        "output": str(output_path),
        "cache_dir": str(cache_dir),
        "tool_cache_root": str(tool_cache_root),
        "base_url": base_url,
        "model": model,
        "records_seen": min(len(records), args.limit) if args.limit is not None else len(records),
        "records_written": count,
        "generated": dict(generated),
        "reused": dict(reused),
        "counters": dict(counters),
        "failed": len(failures),
        "failures": failures[:10],
    }
    write_json(cache_dir / "manifest.json", manifest)
    write_json(output_path.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
