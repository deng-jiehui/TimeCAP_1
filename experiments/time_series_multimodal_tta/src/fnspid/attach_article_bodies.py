from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from .common import OUTPUT_ROOT, compact_text, read_jsonl, write_json, write_jsonl
except ImportError:
    from common import OUTPUT_ROOT, compact_text, read_jsonl, write_json, write_jsonl


DEFAULT_INPUT = OUTPUT_ROOT / "fnspid_strict_v3_raw.jsonl"
DEFAULT_ARTICLE_POOL = OUTPUT_ROOT / "fnspid_strict_v3_article_bodies.jsonl"
DEFAULT_OUTPUT = OUTPUT_ROOT / "fnspid_strict_v3_raw_with_article_bodies.jsonl"
SCHEMA_VERSION = "fnspid_raw_with_article_bodies_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Attach offline-crawled article bodies to every FNSPID news item by URL. No LLM selection."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--article_pool", default=str(DEFAULT_ARTICLE_POOL))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--min_article_chars", type=int, default=300)
    parser.add_argument("--max_article_chars", type=int, default=8000)
    parser.add_argument(
        "--replace_text",
        action="store_true",
        default=False,
        help="Replace news_texts[].text with article text when usable; otherwise keep original title fallback.",
    )
    return parser.parse_args()


def normalize_url(value: Any) -> str:
    text = str(value or "").strip()
    return text if text.startswith(("http://", "https://")) else ""


def load_article_pool(path: Path, min_article_chars: int, max_article_chars: int) -> dict[str, dict[str, Any]]:
    pool = {}
    for row in read_jsonl(path):
        url = normalize_url(row.get("url"))
        if not url:
            continue
        article = row.get("article", {})
        if not isinstance(article, dict):
            article = {}
        text = compact_text(str(article.get("text", "")), max_chars=max_article_chars)
        text_chars = len(text)
        usable = bool(row.get("usable")) and text_chars >= min_article_chars
        pool[url] = {
            "url": url,
            "final_url": row.get("final_url", ""),
            "usable": usable,
            "ok": bool(row.get("ok")),
            "status": int(row.get("status") or 0),
            "source_count": int(row.get("source_count") or 0),
            "title": article.get("title", ""),
            "published_date": article.get("published_date", ""),
            "text": text,
            "text_chars": text_chars,
            "quality_flags": article.get("quality_flags", []),
            "extraction_method": article.get("extraction_method", ""),
        }
    return pool


def attach_article(news: dict[str, Any], article: dict[str, Any] | None, replace_text: bool) -> dict[str, Any]:
    output = dict(news)
    original_text = str(news.get("text", "") or "")
    original_source = str(news.get("text_source", "") or "")
    if article is None:
        output["article_body"] = {
            "available": False,
            "usable": False,
            "text_chars": 0,
            "quality_flags": ["missing_from_article_pool"],
        }
        return output

    usable = bool(article.get("usable"))
    article_text = str(article.get("text", "") or "")
    output["article_body"] = {
        "available": True,
        "usable": usable,
        "ok": bool(article.get("ok")),
        "status": int(article.get("status") or 0),
        "final_url": article.get("final_url", ""),
        "title": article.get("title", ""),
        "published_date": article.get("published_date", ""),
        "text": article_text if usable else "",
        "text_chars": int(article.get("text_chars") or 0),
        "quality_flags": article.get("quality_flags", []),
        "extraction_method": article.get("extraction_method", ""),
    }
    if usable:
        output["article_text"] = article_text
        output["article_text_source"] = "article_body_pool"
        output["article_text_chars"] = int(article.get("text_chars") or 0)
        if replace_text:
            output["text_original"] = original_text
            output["text_source_original"] = original_source
            output["text"] = article_text
            output["text_source"] = "article_body_pool"
    else:
        output["article_text"] = ""
        output["article_text_source"] = "unusable_article_body_pool"
        output["article_text_chars"] = int(article.get("text_chars") or 0)
    return output


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    article_pool_path = Path(args.article_pool)
    output_path = Path(args.output)
    pool = load_article_pool(
        article_pool_path,
        min_article_chars=args.min_article_chars,
        max_article_chars=args.max_article_chars,
    )

    output_rows = []
    counters = Counter()
    for row in read_jsonl(input_path):
        out = dict(row)
        out["article_body_schema_version"] = SCHEMA_VERSION
        news_rows = []
        for news in row.get("news_texts", []) or []:
            if not isinstance(news, dict):
                continue
            url = normalize_url(news.get("url"))
            article = pool.get(url)
            attached = attach_article(news, article, replace_text=args.replace_text)
            body = attached.get("article_body", {})
            counters["news_items"] += 1
            counters[f"article_available:{bool(body.get('available'))}"] += 1
            counters[f"article_usable:{bool(body.get('usable'))}"] += 1
            counters[f"article_status:{body.get('status', 0)}"] += 1
            if args.replace_text and body.get("usable"):
                counters["text_replaced"] += 1
            news_rows.append(attached)
        out["news_texts"] = news_rows
        output_rows.append(out)

    count = write_jsonl(output_path, output_rows)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "input": str(input_path),
        "article_pool": str(article_pool_path),
        "output": str(output_path),
        "records_written": count,
        "article_pool_urls": len(pool),
        "replace_text": args.replace_text,
        "min_article_chars": args.min_article_chars,
        "max_article_chars": args.max_article_chars,
        "counters": dict(counters),
    }
    write_json(output_path.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
