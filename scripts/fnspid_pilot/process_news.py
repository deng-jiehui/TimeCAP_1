import argparse
import csv
import hashlib
from pathlib import Path

import config
from utils import compact_text, ensure_dirs, parse_date, raise_csv_limit, row_get, write_json


NEWS_COLUMNS = [
    "news_id",
    "ticker",
    "publish_date",
    "publish_datetime",
    "time_precision",
    "title",
    "text",
    "source",
    "author",
    "url",
    "leakage_flag",
]


def contains_alias(text: str, ticker: str) -> bool:
    haystack = (text or "").lower()
    if ticker.lower() in haystack.split():
        return True
    return any(alias in haystack for alias in config.COMPANY_ALIASES.get(ticker, []))


def infer_tickers(row: dict) -> list[str]:
    symbol_text = row_get(row, "stock_symbol", "Stock_symbol", "symbol", "ticker").upper()
    symbols = {s.strip().upper() for s in symbol_text.replace(";", ",").replace("|", ",").split(",") if s.strip()}
    matched = [ticker for ticker in config.TICKERS if ticker in symbols]
    if matched:
        return matched

    title = row_get(row, "article_title", "title", "headline")
    article = row_get(row, "article", "text", "content", "description")
    text = f"{title} {article}"
    return [ticker for ticker in config.TICKERS if contains_alias(text, ticker)]


def make_news_id(ticker: str, publish_date: str, title: str, url: str) -> str:
    key = f"{ticker}|{publish_date}|{title}|{url}".encode("utf-8", errors="ignore")
    return hashlib.sha1(key).hexdigest()[:16]


def stream_filter_news(news_csv: Path, out_path: Path, max_rows: int | None = None) -> dict:
    raise_csv_limit()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = {
        "input_rows": 0,
        "kept_rows": 0,
        "invalid_date_rows": 0,
        "empty_text_rows": 0,
        "rows_by_ticker": {ticker: 0 for ticker in config.TICKERS},
    }
    seen_ids = set()
    with news_csv.open("r", encoding="utf-8", errors="replace", newline="") as src, out_path.open("w", encoding="utf-8", newline="") as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=NEWS_COLUMNS)
        writer.writeheader()
        for row in reader:
            stats["input_rows"] += 1
            if max_rows and stats["input_rows"] > max_rows:
                break
            title = compact_text(row_get(row, "article_title", "title", "headline"), max_chars=700)
            article = compact_text(row_get(row, "article", "text", "content", "description"), max_chars=4000)
            if not title and not article:
                stats["empty_text_rows"] += 1
                continue
            date_text = row_get(row, "date", "published_date", "publish_date", "datetime")
            publish_date, publish_datetime, precision = parse_date(date_text)
            if not publish_date:
                stats["invalid_date_rows"] += 1
                continue
            tickers = infer_tickers(row)
            if not tickers:
                continue
            source = row_get(row, "publisher", "source")
            author = row_get(row, "author")
            url = row_get(row, "url", "link")
            for ticker in tickers:
                news_id = make_news_id(ticker, publish_date, title, url)
                if news_id in seen_ids:
                    continue
                seen_ids.add(news_id)
                writer.writerow(
                    {
                        "news_id": news_id,
                        "ticker": ticker,
                        "publish_date": publish_date,
                        "publish_datetime": publish_datetime,
                        "time_precision": precision,
                        "title": title,
                        "text": article,
                        "source": source,
                        "author": author,
                        "url": url,
                        "leakage_flag": "date_only_uncertain" if precision == "date" else "pass",
                    }
                )
                stats["kept_rows"] += 1
                stats["rows_by_ticker"][ticker] += 1
            if stats["input_rows"] % 500000 == 0:
                print(f"Scanned {stats['input_rows']} rows, kept {stats['kept_rows']}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-filter FNSPID external news for pilot tickers.")
    parser.add_argument("--news-csv", type=Path, default=config.NEWS_CSV)
    parser.add_argument("--out", type=Path, default=config.NEWS_CLEAN_CSV)
    parser.add_argument("--max-rows", type=int, default=None, help="Debug limit for quick dry runs.")
    args = parser.parse_args()

    ensure_dirs(args.out.parent)
    if not args.news_csv.exists():
        raise FileNotFoundError(f"Missing {args.news_csv}. Run download_data.py first.")

    stats = stream_filter_news(args.news_csv, args.out, args.max_rows)
    write_json(args.out.parent / "news_audit.json", stats)
    print(f"Wrote {args.out} with {stats['kept_rows']} rows")


if __name__ == "__main__":
    main()

