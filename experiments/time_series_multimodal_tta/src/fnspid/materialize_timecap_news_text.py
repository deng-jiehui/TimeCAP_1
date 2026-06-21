from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from .common import OUTPUT_ROOT, REPO_ROOT, compact_text, read_jsonl, write_json, write_jsonl
    from .generate_react_evidence import build_selected_news, title_selection_for_record
    from .llm_modules import (
        build_client_from_args,
        default_search_query,
        deterministic_title_selection,
        json_call_with_repair,
        load_default_env_files,
        slugify,
        title_candidates,
    )
    from .react_news_tools import DEFAULT_TOOL_CACHE_ROOT
except ImportError:
    from common import OUTPUT_ROOT, REPO_ROOT, compact_text, read_jsonl, write_json, write_jsonl
    from generate_react_evidence import build_selected_news, title_selection_for_record
    from llm_modules import (
        build_client_from_args,
        default_search_query,
        deterministic_title_selection,
        json_call_with_repair,
        load_default_env_files,
        slugify,
        title_candidates,
    )
    from react_news_tools import DEFAULT_TOOL_CACHE_ROOT


DEFAULT_INPUT = OUTPUT_ROOT / "fnspid_strict_v2_raw.jsonl"
DEFAULT_OUTPUT = OUTPUT_ROOT / "fnspid_strict_v2_timecap_news_summary.jsonl"
DEFAULT_CACHE_ROOT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "cache"
    / "fnspid_timecap_news_summary"
)
SUMMARY_SCHEMA_VERSION = "fnspid_timecap_news_summary_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize FNSPID news summaries directly into news_texts[].text for TimeCAP text encoders."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--cache_root", default=str(DEFAULT_CACHE_ROOT))
    parser.add_argument("--tool_cache_root", default=str(DEFAULT_TOOL_CACHE_ROOT))
    parser.add_argument("--variant", default=SUMMARY_SCHEMA_VERSION)
    parser.add_argument("--mode", choices=["online", "cached", "refresh"], default="online")
    parser.add_argument("--selection_mode", choices=["llm", "deterministic", "all"], default="llm")
    parser.add_argument("--summary_mode", choices=["llm", "extractive"], default="llm")
    parser.add_argument("--tool_mode", choices=["disabled", "cached", "online", "refresh"], default="online")
    parser.add_argument("--dry_run", action="store_true", default=False)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--continue_on_error", action="store_true", default=False)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--title_top_k", type=int, default=5)
    parser.add_argument("--max_news_candidates", type=int, default=8)
    parser.add_argument("--search_top_k", type=int, default=5)
    parser.add_argument("--fetch_top_k", type=int, default=2)
    parser.add_argument("--min_article_chars", type=int, default=300)
    parser.add_argument("--max_article_chars", type=int, default=5000)
    parser.add_argument("--max_summary_chars", type=int, default=520)
    parser.add_argument("--summary_words", type=int, default=75)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=900)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--thinking_type", choices=["enabled", "disabled"], default="disabled")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def digest_payload(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=True, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:14]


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
                "reason": "kept by selection_mode=all",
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


def selection_for_record(client, record: dict[str, Any], args: argparse.Namespace, cache_dir: Path, idx: int):
    if args.selection_mode == "all":
        return all_title_selection(record, top_k=args.title_top_k, max_candidates=args.max_news_candidates), False
    if args.selection_mode == "deterministic":
        return deterministic_title_selection(
            record,
            top_k=args.title_top_k,
            max_candidates=args.max_news_candidates,
        ), False
    return title_selection_for_record(client, record, args, cache_dir, idx)


def normalize_enum(value: Any, allowed: set[str], default: str) -> str:
    text = str(value or "").strip().lower().replace(" ", "_")
    return text if text in allowed else default


def build_summary_messages(
    record: dict[str, Any],
    news: dict[str, Any],
    max_summary_chars: int,
    summary_words: int,
) -> list[dict[str, str]]:
    article_excerpt = compact_text(
        str(news.get("enriched_text") or news.get("text") or news.get("title", "")),
        max_chars=3500,
    )
    payload = {
        "ticker": record.get("ticker", ""),
        "publish_date": news.get("publish_date", ""),
        "source": news.get("source", ""),
        "title": news.get("title", ""),
        "url": news.get("url", ""),
        "enriched_url": news.get("enriched_url", ""),
        "local_text_source": news.get("text_source", ""),
        "enriched_text_source": news.get("enriched_text_source", ""),
        "article_excerpt": article_excerpt,
    }
    system = (
        "You are a strict financial-news summarizer for a TimeCAP text encoder. "
        "Return exactly one JSON object. Do not add markdown or commentary."
    )
    user = "\n".join(
        [
            "Task: summarize one pre-prediction news item so a TimeCAP text encoder can read it directly.",
            f"schema_version: {SUMMARY_SCHEMA_VERSION}",
            "Rules:",
            "- Use only the provided title/article excerpt and metadata.",
            "- Do not use the ground-truth label, next_return, or any future information.",
            "- If the article excerpt is title-only, boilerplate, paywalled, or not ticker-specific, say so conservatively.",
            "- Keep the summary concise and factual; do not predict the label.",
            f"- The summary must be at most {summary_words} words and {max_summary_chars} characters.",
            "",
            "Return this JSON shape:",
            "{",
            f'  "schema_version": "{SUMMARY_SCHEMA_VERSION}",',
            '  "summary": "<concise summary>",',
            '  "relevance": "low|medium|high",',
            '  "ticker_specificity": "ticker_specific|peer_or_supplier|sector|macro|unknown",',
            '  "direction_hint": "down|stable|up|mixed|unknown",',
            '  "quality_flags": ["title_only|boilerplate_or_paywall|broad_market|weak_ticker_specificity"]',
            "}",
            "",
            "News item:",
            json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True),
        ]
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def extractive_summary(record: dict[str, Any], news: dict[str, Any], max_summary_chars: int) -> dict[str, Any]:
    title = compact_text(str(news.get("title", "")), max_chars=240)
    text = compact_text(str(news.get("enriched_text") or news.get("text") or ""), max_chars=900)
    source = str(news.get("enriched_text_source") or news.get("text_source") or "unknown")
    flags = []
    if source == "title_fallback":
        flags.append("title_only")
    if len(text) < 120:
        flags.append("weak_ticker_specificity")
    summary_parts = [f"{record.get('ticker')} news"]
    if news.get("publish_date"):
        summary_parts.append(f"on {news.get('publish_date')}")
    if title:
        summary_parts.append(f"title: {title}")
    if text and text != title:
        first_sentence = re.split(r"(?<=[.!?])\\s+", text.strip())[0]
        summary_parts.append(f"excerpt: {first_sentence}")
    summary = compact_text("; ".join(summary_parts), max_chars=max_summary_chars)
    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "summary": summary,
        "relevance": str(news.get("selected_relevance") or "medium"),
        "ticker_specificity": "unknown",
        "direction_hint": "unknown",
        "quality_flags": flags,
    }


def parse_summary(raw: dict[str, Any], max_summary_chars: int) -> dict[str, Any]:
    summary = compact_text(str(raw.get("summary", "")), max_chars=max_summary_chars)
    if not summary:
        raise ValueError("missing summary")
    flags = raw.get("quality_flags", [])
    if not isinstance(flags, list):
        flags = []
    allowed_flags = {"title_only", "boilerplate_or_paywall", "broad_market", "weak_ticker_specificity"}
    clean_flags = []
    for flag in flags:
        text = str(flag or "").strip().lower().replace(" ", "_")
        if text in allowed_flags and text not in clean_flags:
            clean_flags.append(text)
    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "summary": summary,
        "relevance": normalize_enum(raw.get("relevance"), {"low", "medium", "high"}, "medium"),
        "ticker_specificity": normalize_enum(
            raw.get("ticker_specificity"),
            {"ticker_specific", "peer_or_supplier", "sector", "macro", "unknown"},
            "unknown",
        ),
        "direction_hint": normalize_enum(
            raw.get("direction_hint"),
            {"down", "stable", "up", "mixed", "unknown"},
            "unknown",
        ),
        "quality_flags": clean_flags,
    }


def summary_cache_payload(args: argparse.Namespace, record: dict[str, Any], news: dict[str, Any]) -> dict[str, Any]:
    return {
        "ticker": record.get("ticker", ""),
        "news_id": news.get("news_id", ""),
        "publish_date": news.get("publish_date", ""),
        "source": news.get("source", ""),
        "title": news.get("title", ""),
        "enriched_text_source": news.get("enriched_text_source", ""),
        "enriched_url": news.get("enriched_url", ""),
        "enriched_text": news.get("enriched_text", ""),
        "summary_words": args.summary_words,
        "max_summary_chars": args.max_summary_chars,
        "schema_version": SUMMARY_SCHEMA_VERSION,
    }


def sample_scoped_summary_cache_path(cache_dir: Path, args: argparse.Namespace, record: dict[str, Any], news: dict[str, Any]) -> Path:
    payload = {
        "sample_id": record.get("sample_id", ""),
        "ticker": record.get("ticker", ""),
        "prediction_date": record.get("prediction_date", ""),
        "news_id": news.get("news_id", ""),
        "publish_date": news.get("publish_date", ""),
        "source": news.get("source", ""),
        "title": news.get("title", ""),
        "enriched_text_source": news.get("enriched_text_source", ""),
        "enriched_url": news.get("enriched_url", ""),
        "enriched_text": news.get("enriched_text", ""),
        "summary_words": args.summary_words,
        "max_summary_chars": args.max_summary_chars,
        "schema_version": SUMMARY_SCHEMA_VERSION,
    }
    scope = f"{args.summary_mode}_words{args.summary_words}_chars{args.max_summary_chars}"
    return cache_dir / "summaries" / scope / f"{record['sample_id']}_{news['news_id']}_{digest_payload(payload)}.json"


def legacy_summary_cache_path(cache_dir: Path, args: argparse.Namespace, record: dict[str, Any], news: dict[str, Any]) -> Path:
    payload = {
        "sample_id": record.get("sample_id", ""),
        "news_id": news.get("news_id", ""),
        "title": news.get("title", ""),
        "enriched_text_source": news.get("enriched_text_source", ""),
        "enriched_url": news.get("enriched_url", ""),
        "enriched_text": news.get("enriched_text", ""),
        "summary_words": args.summary_words,
        "max_summary_chars": args.max_summary_chars,
    }
    scope = (
        f"{args.summary_mode}_sel{args.selection_mode}_k{args.title_top_k}_"
        f"tool{args.tool_mode}_min{args.min_article_chars}"
    )
    return cache_dir / "summaries" / scope / f"{record['sample_id']}_{news['news_id']}_{digest_payload(payload)}.json"


def summary_cache_paths(cache_dir: Path, args: argparse.Namespace, record: dict[str, Any], news: dict[str, Any]) -> tuple[Path, list[Path]]:
    payload = summary_cache_payload(args, record, news)
    scope = f"{args.summary_mode}_words{args.summary_words}_chars{args.max_summary_chars}"
    ticker = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(record.get("ticker", "ticker"))).strip("_") or "ticker"
    news_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(news.get("news_id", "news"))).strip("_") or "news"
    primary = cache_dir / "summaries" / scope / f"{ticker}_{news_id}_{digest_payload(payload)}.json"
    return primary, [
        sample_scoped_summary_cache_path(cache_dir, args, record, news),
        legacy_summary_cache_path(cache_dir, args, record, news),
    ]


def summary_cache_path(cache_dir: Path, args: argparse.Namespace, record: dict[str, Any], news: dict[str, Any]) -> Path:
    primary, _aliases = summary_cache_paths(cache_dir, args, record, news)
    return primary


def read_cached_summary(path: Path, aliases: list[Path]) -> tuple[Optional[dict[str, Any]], Optional[Path]]:
    for candidate in [path, *aliases]:
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8")), candidate
    return None, None


def summarize_news(client, record: dict[str, Any], news: dict[str, Any], args: argparse.Namespace, cache_dir: Path, seed: int):
    if args.summary_mode == "extractive":
        return extractive_summary(record, news, args.max_summary_chars), False

    path, aliases = summary_cache_paths(cache_dir, args, record, news)
    if args.mode != "refresh":
        cached, source_path = read_cached_summary(path, aliases)
        if cached is not None:
            if source_path != path:
                write_json(path, cached)
            return cached, True
    if args.mode == "cached":
        checked = ", ".join(str(candidate) for candidate in [path, *aliases])
        raise FileNotFoundError(f"missing cached summary. checked: {checked}")
    if client is None:
        raise RuntimeError("LLM client is required for summary_mode=llm")

    messages = build_summary_messages(
        record,
        news,
        max_summary_chars=args.max_summary_chars,
        summary_words=args.summary_words,
    )
    summary = json_call_with_repair(
        client=client,
        messages=messages,
        parser=lambda raw: parse_summary(raw, args.max_summary_chars),
        retries=args.retries,
        seed=seed,
        repair_instruction="Repair the news-summary JSON with a concise supported summary.",
    )
    write_json(path, summary)
    return summary, False


def materialize_row(
    client,
    record: dict[str, Any],
    args: argparse.Namespace,
    cache_dir: Path,
    tool_cache_root: Path,
    idx: int,
) -> tuple[dict[str, Any], Counter, Counter]:
    counters = Counter()
    reused = Counter()
    selection, selection_reused = selection_for_record(client, record, args, cache_dir, idx)
    reused["title_selection"] += int(selection_reused)

    selected_news, tool_trace = build_selected_news(record, selection, args, tool_cache_root)
    summaries_by_id = {}
    for local_idx, news in enumerate(selected_news):
        summary, summary_reused = summarize_news(
            client,
            record,
            news,
            args,
            cache_dir,
            seed=args.seed + idx * 100 + local_idx,
        )
        summaries_by_id[str(news["news_id"])] = summary
        reused["summary"] += int(summary_reused)
        counters[f"summary_relevance:{summary['relevance']}"] += 1
        counters[f"summary_source:{news.get('enriched_text_source', 'unknown')}"] += 1
        for flag in summary.get("quality_flags", []):
            counters[f"summary_flag:{flag}"] += 1

    selected_ids = {str(item.get("news_id", "")) for item in selected_news}
    output_news = []
    original_by_id = {str(item.get("news_id", "")): item for item in record.get("news_texts", [])}
    selected_order = [str(item.get("news_id", "")) for item in selected_news]
    for news_id in selected_order:
        original = dict(original_by_id.get(news_id, {}))
        summary = summaries_by_id.get(news_id)
        if not summary:
            continue
        original["raw_text"] = original.get("text", "")
        original["raw_text_source"] = original.get("text_source", "")
        original["text"] = summary["summary"]
        original["text_source"] = "llm_news_summary" if args.summary_mode == "llm" else "extractive_news_summary"
        original["summary_metadata"] = {
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "selection_mode": args.selection_mode,
            "tool_mode": args.tool_mode,
            "summary_mode": args.summary_mode,
            "selected": news_id in selected_ids,
            "relevance": summary.get("relevance", ""),
            "ticker_specificity": summary.get("ticker_specificity", ""),
            "direction_hint": summary.get("direction_hint", ""),
            "quality_flags": summary.get("quality_flags", []),
        }
        output_news.append(original)

    row = dict(record)
    row["news_texts_original"] = record.get("news_texts", [])
    row["news_texts"] = output_news
    row["retrieved_news_count"] = len(output_news)
    row["timecap_news_summary_trace"] = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "selection": selection,
        "tool_trace": tool_trace,
        "selected_news_count": len(output_news),
    }
    for call in tool_trace:
        counters[f"tool:{call.get('tool', 'unknown')}"] += 1
        if call.get("ok"):
            counters[f"tool_ok:{call.get('tool', 'unknown')}"] += 1
        for flag in call.get("quality_flags", []):
            counters[f"tool_quality:{flag}"] += 1
    return row, counters, reused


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
        (args.summary_mode == "llm" and args.mode in {"online", "refresh"})
        or (args.selection_mode == "llm" and args.mode in {"online", "refresh"})
    )
    client = build_client_from_args(args) if needs_client else None

    rows = []
    failures = []
    counters = Counter()
    reused = Counter()
    records = list(read_jsonl(input_path))
    for idx, record in enumerate(records):
        if args.limit is not None and idx >= args.limit:
            break
        try:
            row, row_counters, row_reused = materialize_row(
                client,
                record,
                args,
                cache_dir=cache_dir,
                tool_cache_root=tool_cache_root,
                idx=idx,
            )
            rows.append(row)
            counters.update(row_counters)
            reused.update(row_reused)
        except Exception as exc:
            failures.append({"sample_id": str(record.get("sample_id", "")), "error": str(exc)})
            if not args.continue_on_error:
                raise
        finally:
            if args.sleep > 0:
                time.sleep(args.sleep)

    count = write_jsonl(output_path, rows)
    manifest = {
        "dataset": "fnspid_subset",
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "variant": args.variant,
        "mode": args.mode,
        "selection_mode": args.selection_mode,
        "summary_mode": args.summary_mode,
        "tool_mode": args.tool_mode,
        "input": str(input_path),
        "output": str(output_path),
        "cache_dir": str(cache_dir),
        "tool_cache_root": str(tool_cache_root),
        "base_url": base_url,
        "model": model,
        "records_seen": min(len(records), args.limit) if args.limit is not None else len(records),
        "records_written": count,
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
