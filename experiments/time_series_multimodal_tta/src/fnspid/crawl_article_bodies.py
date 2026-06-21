from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from .common import OUTPUT_ROOT, compact_text, read_jsonl, write_json, write_jsonl
    from .react_news_tools import DEFAULT_TOOL_CACHE_ROOT, extract_article_text, fetch_url
except ImportError:
    from common import OUTPUT_ROOT, compact_text, read_jsonl, write_json, write_jsonl
    from react_news_tools import DEFAULT_TOOL_CACHE_ROOT, extract_article_text, fetch_url


DEFAULT_INPUT = OUTPUT_ROOT / "fnspid_strict_v3_raw.jsonl"
DEFAULT_OUTPUT = OUTPUT_ROOT / "fnspid_strict_v3_article_bodies.jsonl"
ARTICLE_BODY_SCHEMA_VERSION = "fnspid_article_body_pool_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Bulk-crawl all unique article URLs from FNSPID JSONL and build an offline article-body pool. "
            "This script does not use LLM title selection."
        )
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--tool_cache_root", default=str(DEFAULT_TOOL_CACHE_ROOT))
    parser.add_argument("--mode", choices=["online", "cached", "refresh"], default="online")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of unique URLs to process.")
    parser.add_argument("--sleep", type=float, default=0.05)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--max_article_chars", type=int, default=8000)
    parser.add_argument("--min_article_chars", type=int, default=300)
    parser.add_argument("--max_bytes", type=int, default=2_000_000)
    parser.add_argument("--continue_on_error", action="store_true", default=False)
    parser.add_argument("--flush_every", type=int, default=50, help="Rewrite output JSONL every N crawled URLs.")
    parser.add_argument(
        "--only_missing",
        action="store_true",
        default=False,
        help="If output exists, reuse rows already present and crawl only URLs missing from the output.",
    )
    return parser.parse_args()


def normalize_url(url: Any) -> str:
    text = str(url or "").strip()
    if text.startswith(("http://", "https://")):
        return text
    return ""


def compact_list(values: list[str], max_items: int = 20, max_chars: int = 300) -> list[str]:
    output = []
    seen = set()
    for value in values:
        text = compact_text(str(value or ""), max_chars=max_chars)
        if not text or text in seen:
            continue
        seen.add(text)
        output.append(text)
        if len(output) >= max_items:
            break
    return output


def collect_url_index(input_path: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(input_path):
        sample_id = str(row.get("sample_id", ""))
        ticker = str(row.get("ticker", ""))
        prediction_date = str(row.get("prediction_date", ""))
        split = str(row.get("split", ""))
        for idx, news in enumerate(row.get("news_texts", []) or [], start=1):
            if not isinstance(news, dict):
                continue
            url = normalize_url(news.get("url"))
            if not url:
                continue
            entry = index.setdefault(
                url,
                {
                    "url": url,
                    "news_ids": [],
                    "sample_ids": [],
                    "tickers": [],
                    "prediction_dates": [],
                    "publish_dates": [],
                    "titles": [],
                    "sources": Counter(),
                    "splits": Counter(),
                    "records": [],
                },
            )
            news_id = str(news.get("news_id") or f"{sample_id}_news_{idx}")
            entry["news_ids"].append(news_id)
            entry["sample_ids"].append(sample_id)
            entry["tickers"].append(ticker)
            entry["prediction_dates"].append(prediction_date)
            entry["publish_dates"].append(str(news.get("publish_date", "")))
            entry["titles"].append(str(news.get("title", "")))
            entry["sources"][str(news.get("source", "") or "unknown")] += 1
            entry["splits"][split or "unknown"] += 1
            entry["records"].append(
                {
                    "news_id": news_id,
                    "sample_id": sample_id,
                    "ticker": ticker,
                    "split": split,
                    "prediction_date": prediction_date,
                    "publish_date": str(news.get("publish_date", "")),
                    "source": str(news.get("source", "")),
                    "title": compact_text(str(news.get("title", "")), max_chars=500),
                }
            )
    return index


def load_existing_rows(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = {}
    for row in read_jsonl(path):
        url = normalize_url(row.get("url"))
        if url:
            rows[url] = row
    return rows


def crawl_one(
    url: str,
    entry: dict[str, Any],
    args: argparse.Namespace,
    cache_root: Path,
) -> dict[str, Any]:
    fetched = fetch_url(
        url,
        cache_root=cache_root,
        mode=args.mode,
        timeout=args.timeout,
        max_bytes=args.max_bytes,
    )
    extracted = extract_article_text(
        fetched.get("text", ""),
        url=fetched.get("final_url") or url,
        max_chars=args.max_article_chars,
    )
    text = str(extracted.get("text") or "")
    text_chars = len(text)
    usable = (
        bool(fetched.get("ok"))
        and bool(extracted.get("usable"))
        and text_chars >= args.min_article_chars
    )
    quality_flags = list(extracted.get("quality_flags", []))
    if not fetched.get("ok"):
        quality_flags.append("fetch_not_ok")
    status = int(fetched.get("status") or 0)
    if status >= 400:
        quality_flags.append(f"http_status:{status}")
    if text_chars < args.min_article_chars:
        quality_flags.append("below_min_article_chars")
    quality_flags = list(dict.fromkeys(quality_flags))
    return {
        "schema_version": ARTICLE_BODY_SCHEMA_VERSION,
        "url": url,
        "final_url": fetched.get("final_url") or url,
        "ok": bool(fetched.get("ok")),
        "usable": usable,
        "status": status,
        "cache_status": fetched.get("cache_status", ""),
        "content_type": fetched.get("content_type", ""),
        "fetch_error": fetched.get("error", ""),
        "fetched_at": fetched.get("fetched_at", ""),
        "source_count": len(entry.get("records", [])),
        "news_ids": compact_list(entry.get("news_ids", []), max_items=200, max_chars=120),
        "sample_ids": compact_list(entry.get("sample_ids", []), max_items=200, max_chars=120),
        "tickers": compact_list(entry.get("tickers", []), max_items=50, max_chars=20),
        "prediction_dates": compact_list(entry.get("prediction_dates", []), max_items=200, max_chars=20),
        "publish_dates": compact_list(entry.get("publish_dates", []), max_items=200, max_chars=20),
        "titles": compact_list(entry.get("titles", []), max_items=20, max_chars=500),
        "sources": dict(entry.get("sources", {})),
        "splits": dict(entry.get("splits", {})),
        "records": entry.get("records", []),
        "article": {
            "title": extracted.get("title", ""),
            "description": extracted.get("description", ""),
            "published_date": extracted.get("published_date", ""),
            "published_date_candidates": extracted.get("published_date_candidates", []),
            "text": text,
            "text_chars": text_chars,
            "extraction_method": extracted.get("extraction_method", ""),
            "quality_flags": quality_flags,
        },
    }


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    cache_root = Path(args.tool_cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    index = collect_url_index(input_path)
    existing = load_existing_rows(output_path) if args.only_missing else {}
    urls = sorted(index)
    if args.limit is not None:
        urls = urls[: args.limit]

    output_rows = []
    counters = Counter()
    failures = []
    started = time.time()

    for pos, url in enumerate(urls, start=1):
        if url in existing:
            row = existing[url]
            output_rows.append(row)
            counters["reused_existing_output"] += 1
            counters[f"usable:{bool(row.get('usable'))}"] += 1
            continue
        try:
            row = crawl_one(url, index[url], args=args, cache_root=cache_root)
            output_rows.append(row)
            counters[f"ok:{row['ok']}"] += 1
            counters[f"usable:{row['usable']}"] += 1
            counters[f"status:{row['status']}"] += 1
            counters[f"cache:{row['cache_status']}"] += 1
        except Exception as exc:
            failures.append({"url": url, "error": str(exc)})
            if not args.continue_on_error:
                raise
        if args.flush_every > 0 and pos % args.flush_every == 0:
            write_jsonl(output_path, output_rows)
        if args.sleep > 0 and pos < len(urls):
            time.sleep(args.sleep)

    count = write_jsonl(output_path, output_rows)
    manifest = {
        "schema_version": ARTICLE_BODY_SCHEMA_VERSION,
        "input": str(input_path),
        "output": str(output_path),
        "tool_cache_root": str(cache_root),
        "mode": args.mode,
        "only_missing": args.only_missing,
        "unique_urls_total": len(index),
        "unique_urls_seen": len(urls),
        "records_written": count,
        "min_article_chars": args.min_article_chars,
        "max_article_chars": args.max_article_chars,
        "elapsed_sec": round(time.time() - started, 3),
        "counters": dict(counters),
        "failed": len(failures),
        "failures": failures[:20],
    }
    write_json(output_path.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
