from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
RAW_DIR = REPO_ROOT / "experiments" / "data" / "raw" / "fnspid"
FNSPID_PRICE_ZIP = RAW_DIR / "full_history.zip"
FNSPID_NEWS_CSV = RAW_DIR / "All_external.csv"

OUTPUT_ROOT = REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "data" / "fnspid"
RAW_JSONL = OUTPUT_ROOT / "fnspid_subset_raw.jsonl"
IC_JSONL = OUTPUT_ROOT / "fnspid_subset_incontext.jsonl"
SE_JSONL = OUTPUT_ROOT / "fnspid_subset_structured.jsonl"
AUDIT_JSON = OUTPUT_ROOT / "fnspid_subset_audit.json"

DEFAULT_TICKERS = ("AAPL", "MSFT", "A")
DEFAULT_LIMIT_PER_TICKER = 40
DEFAULT_LOOKBACK_DAYS = 7

LABEL_NAMES = ("down", "stable", "up")
LABEL_TO_ID = {name: idx for idx, name in enumerate(LABEL_NAMES)}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")


def write_jsonl(path: Path, rows) -> int:
    ensure_dir(path.parent)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True, sort_keys=True))
            f.write("\n")
            count += 1
    return count


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def normalize_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")


def row_get(row: dict, *candidates: str, default: str = "") -> str:
    normalized = {normalize_key(k): v for k, v in row.items()}
    for name in candidates:
        value = normalized.get(normalize_key(name))
        if value is not None:
            return str(value).strip()
    return default


def parse_float(value, default=None):
    if value is None:
        return default
    text = str(value).strip().replace(",", "")
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def parse_date(value):
    if value is None:
        return "", "", "missing"
    text = str(value).strip().strip('"')
    if not text:
        return "", "", "missing"
    cleaned = text.replace(" UTC", "+00:00").replace("Z", "+00:00")
    formats = [
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S %z",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%m/%d/%Y",
        "%B %d, %Y",
        "%b %d, %Y",
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(cleaned, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            dt = dt.astimezone(timezone.utc)
            precision = "date" if fmt in {"%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%B %d, %Y", "%b %d, %Y"} else "datetime"
            return dt.date().isoformat(), dt.isoformat(), precision
        except ValueError:
            pass
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
        return dt.date().isoformat(), dt.isoformat(), "datetime"
    except ValueError:
        return "", "", "invalid"


def date_to_ordinal(date_text: str) -> int:
    return datetime.strptime(date_text, "%Y-%m-%d").date().toordinal()


def compact_text(value: str, max_chars: int = 4000) -> str:
    text = re.sub(r"\s+", " ", value or "").strip()
    return text[:max_chars]


def tokenize(text: str):
    return re.findall(r"[a-z][a-z0-9]{2,}", (text or "").lower())


def ticker_hits(text: str, ticker: str, aliases: list[str]) -> int:
    lower = (text or "").lower()
    score = len(re.findall(rf"\b{re.escape(ticker.lower())}\b", lower))
    for alias in aliases:
        score += lower.count(alias)
    return score


def stable_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def split_label_from_return(next_return: float, threshold: float = 0.005) -> tuple[str, int]:
    if next_return > threshold:
        return "up", 2
    if next_return < -threshold:
        return "down", 0
    return "stable", 1


def soft_label_text(label_id: int) -> str:
    return LABEL_NAMES[label_id]


def summarize_news(text: str, max_words: int = 40) -> str:
    words = tokenize(text)
    return " ".join(words[:max_words])


def parse_dt_or_date(value: str) -> datetime | None:
    date_text, dt_text, precision = parse_date(value)
    if not date_text:
        return None
    if precision == "datetime":
        return datetime.fromisoformat(dt_text)
    return datetime.fromisoformat(f"{date_text}T00:00:00+00:00")


def file_candidates(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(path.glob("*.csv"))
    return []


def load_price_rows(zip_path: Path, tickers: tuple[str, ...]) -> dict[str, list[dict]]:
    by_ticker = defaultdict(dict)
    with zipfile.ZipFile(zip_path) as zf:
        wanted = {ticker.upper() for ticker in tickers}
        members = [
            m
            for m in zf.namelist()
            if m.lower().endswith(".csv")
            and not m.endswith("/")
            and Path(m).stem.upper() in wanted
        ]
        for member in members:
            stem = Path(member).stem.upper()
            inferred = stem.upper() if stem.upper() in tickers else ""
            with zf.open(member) as raw:
                text = (line.decode("utf-8", errors="replace") for line in raw)
                reader = csv.DictReader(text)
                for row in reader:
                    ticker = row_get(row, "ticker", "symbol", "stock_symbol", default=inferred).upper()
                    if ticker not in tickers and inferred in tickers:
                        ticker = inferred
                    if ticker not in tickers:
                        continue
                    date = row_get(row, "date", "Date")
                    if not date:
                        continue
                    date = date[:10]
                    close = parse_float(row_get(row, "close", "Close"))
                    adj_close = parse_float(row_get(row, "adj_close", "adj close", "Adj Close"), default=close)
                    if close is None and adj_close is None:
                        continue
                    record = {
                        "ticker": ticker,
                        "date": date,
                        "open": parse_float(row_get(row, "open", "Open")),
                        "high": parse_float(row_get(row, "high", "High")),
                        "low": parse_float(row_get(row, "low", "Low")),
                        "close": close if close is not None else adj_close,
                        "adj_close": adj_close if adj_close is not None else close,
                        "volume": parse_float(row_get(row, "volume", "Volume")),
                    }
                    by_ticker[ticker][date] = record

    output = {}
    for ticker in tickers:
        rows = sorted(by_ticker[ticker].values(), key=lambda r: r["date"])
        prev = None
        returns = []
        volumes = []
        cleaned = []
        for row in rows:
            price = row["adj_close"] if row["adj_close"] is not None else row["close"]
            if prev is None or prev == 0 or price is None:
                ret = None
            else:
                ret = (price / prev) - 1.0
            row["return_1d"] = ret
            returns.append(ret)
            volumes.append(row["volume"])

            recent_returns = [v for v in returns[-5:] if v is not None and not math.isnan(v)]
            if len(recent_returns) >= 2:
                mean = sum(recent_returns) / len(recent_returns)
                var = sum((v - mean) ** 2 for v in recent_returns) / (len(recent_returns) - 1)
                row["volatility_5d"] = math.sqrt(max(var, 0.0))
            else:
                row["volatility_5d"] = 0.0

            recent_volumes = [v for v in volumes[-20:] if v is not None and not math.isnan(v)]
            if len(recent_volumes) >= 2 and row["volume"] is not None:
                mean_v = sum(recent_volumes) / len(recent_volumes)
                var_v = sum((v - mean_v) ** 2 for v in recent_volumes) / (len(recent_volumes) - 1)
                std_v = math.sqrt(max(var_v, 0.0))
                row["volume_zscore_20d"] = (row["volume"] - mean_v) / std_v if std_v > 0 else 0.0
            else:
                row["volume_zscore_20d"] = 0.0

            prev = price
            cleaned.append(row)
        output[ticker] = cleaned
    return output


def load_news_rows(csv_path: Path, tickers: tuple[str, ...], max_rows: int | None = None) -> dict[str, list[dict]]:
    by_ticker = defaultdict(list)
    try:
        import pandas as pd
    except ImportError:
        pd = None

    def append_row(row: dict) -> None:
        publish_date, publish_datetime, precision = parse_date(row_get(row, "date", "published_date", "publish_date", "datetime"))
        if not publish_date:
            return
        symbol_text = row_get(row, "stock_symbol", "Stock_symbol", "symbol", "ticker").upper()
        symbols = {s.strip().upper() for s in symbol_text.replace(";", ",").replace("|", ",").split(",") if s.strip()}
        matched = [ticker for ticker in tickers if ticker in symbols]
        if not matched:
            return

        title = compact_text(row_get(row, "article_title", "title", "headline"), max_chars=700)
        article = compact_text(row_get(row, "article", "text", "content", "description"), max_chars=4000)
        if not article:
            article = compact_text(
                row_get(row, "lsa_summary", "luhn_summary", "textrank_summary", "lexrank_summary"),
                max_chars=4000,
            )
            text_source = "summary"
        else:
            text_source = "article"
        if not article and title:
            article = title
            text_source = "title_fallback"
        if not title and not article:
            return
        source = row_get(row, "publisher", "source")
        author = row_get(row, "author")
        url = row_get(row, "url", "link")
        for ticker in matched:
            news_id = stable_hash(f"{ticker}|{publish_date}|{title}|{url}")
            by_ticker[ticker].append(
                {
                    "news_id": news_id,
                    "ticker": ticker,
                    "publish_date": publish_date,
                    "publish_datetime": publish_datetime,
                    "time_precision": precision,
                    "title": title,
                    "text": article,
                    "text_source": text_source,
                    "source": source,
                    "author": author,
                    "url": url,
                }
            )

    if pd is not None:
        escaped = "|".join(re.escape(ticker) for ticker in tickers)
        symbol_pattern = rf"(?:^|[;,|\s])(?:{escaped})(?=$|[;,|\s])"
        reader = pd.read_csv(
            csv_path,
            dtype=str,
            keep_default_na=False,
            chunksize=200_000,
            nrows=max_rows,
            on_bad_lines="skip",
        )
        for chunk in reader:
            normalized_cols = {normalize_key(col): col for col in chunk.columns}
            symbol_col = None
            for candidate in ("stock_symbol", "symbol", "ticker"):
                if candidate in normalized_cols:
                    symbol_col = normalized_cols[candidate]
                    break
            if symbol_col is None:
                continue
            mask = chunk[symbol_col].str.upper().str.contains(symbol_pattern, regex=True, na=False)
            for row in chunk.loc[mask].to_dict("records"):
                append_row(row)
    else:
        with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row_idx, row in enumerate(reader, start=1):
                if max_rows is not None and row_idx > max_rows:
                    break
                append_row(row)
    for ticker in by_ticker:
        by_ticker[ticker].sort(key=lambda r: (r["publish_date"], r["publish_datetime"], r["news_id"]))
    return by_ticker
