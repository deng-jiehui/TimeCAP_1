import argparse
import csv
import random
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

import config
from utils import date_to_ordinal, ensure_dirs, parse_float, read_jsonl, write_json, write_jsonl


PRICE_FEATURES = [
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "return_1d",
    "volatility_5d",
    "volume_zscore_20d",
]


def read_prices(path: Path) -> dict[str, list[dict]]:
    by_ticker = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ticker = row["ticker"].upper()
            if ticker not in config.TICKERS:
                continue
            record = {"ticker": ticker, "date": row["date"]}
            for feature in PRICE_FEATURES:
                record[feature] = parse_float(row.get(feature), default=0.0)
            by_ticker[ticker].append(record)
    for ticker in by_ticker:
        by_ticker[ticker].sort(key=lambda r: r["date"])
    return dict(by_ticker)


def read_news(path: Path) -> dict[str, list[dict]]:
    by_ticker = defaultdict(list)
    if not path.exists():
        return {ticker: [] for ticker in config.TICKERS}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ticker = row.get("ticker", "").upper()
            if ticker not in config.TICKERS:
                continue
            text = row.get("text", "") or ""
            title = row.get("title", "") or ""
            row["text_len"] = len(text)
            row["title_len"] = len(title)
            row["publish_ord"] = date_to_ordinal(row["publish_date"])
            by_ticker[ticker].append(row)
    for ticker in by_ticker:
        by_ticker[ticker].sort(key=lambda r: (r["publish_date"], r["news_id"]))
    return {ticker: by_ticker.get(ticker, []) for ticker in config.TICKERS}


def assign_split(index: int, total: int) -> str:
    if total <= 0:
        return "train"
    frac = index / total
    if frac < 0.70:
        return "train"
    if frac < 0.80:
        return "val"
    return "test"


def fixed_label(ret: float) -> str:
    if ret > config.FIXED_RETURN_THRESHOLD:
        return "up"
    if ret < -config.FIXED_RETURN_THRESHOLD:
        return "down"
    return "stable"


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    pos = (len(vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    if lo == hi:
        return vals[lo]
    weight = pos - lo
    return vals[lo] * (1 - weight) + vals[hi] * weight


def quantile_label(ret: float, q33: float, q66: float) -> str:
    if ret <= q33:
        return "down"
    if ret >= q66:
        return "up"
    return "stable"


def ticker_hits(text: str, ticker: str) -> int:
    lower = (text or "").lower()
    score = lower.count(ticker.lower())
    for alias in config.COMPANY_ALIASES.get(ticker, []):
        score += lower.count(alias)
    return score


def select_news(news_rows: list[dict], ticker: str, prediction_date: str) -> tuple[list[dict], list[dict]]:
    pred_ord = date_to_ordinal(prediction_date)
    start_ord = pred_ord - config.NEWS_LOOKBACK_DAYS
    candidates = [row for row in news_rows if start_ord <= row["publish_ord"] <= pred_ord]

    def score(row):
        combined = f"{row.get('title', '')} {row.get('text', '')}"
        recency = row["publish_ord"] - start_ord
        alias_score = ticker_hits(combined, ticker)
        has_text = 1 if row.get("text_len", 0) > 100 else 0
        has_title = 1 if row.get("title_len", 0) > 0 else 0
        precise_time = 1 if row.get("time_precision") == "datetime" else 0
        return (recency, alias_score, has_text, has_title, precise_time, row.get("text_len", 0))

    retrieved = sorted(candidates, key=score, reverse=True)[: config.MAX_RETRIEVED_NEWS]
    raw = sorted(candidates, key=lambda r: (r["publish_ord"], r.get("text_len", 0)), reverse=True)[: config.MAX_RAW_NEWS]
    return raw, retrieved


def compact_news(row: dict, include_text: bool = True) -> dict:
    payload = {
        "news_id": row.get("news_id", ""),
        "publish_date": row.get("publish_date", ""),
        "publish_datetime": row.get("publish_datetime", ""),
        "time_precision": row.get("time_precision", ""),
        "title": row.get("title", ""),
        "source": row.get("source", ""),
        "url": row.get("url", ""),
        "leakage_flag": row.get("leakage_flag", ""),
    }
    if include_text:
        payload["text"] = row.get("text", "")
    else:
        payload["text_or_snippet"] = (row.get("text", "") or "")[:500]
    return payload


def build_base_samples(prices_by_ticker: dict[str, list[dict]], news_by_ticker: dict[str, list[dict]]) -> list[dict]:
    samples = []
    for ticker in config.TICKERS:
        rows = prices_by_ticker.get(ticker, [])
        total_possible = max(len(rows) - config.HISTORY_DAYS - 1, 0)
        for local_idx, i in enumerate(range(config.HISTORY_DAYS - 1, len(rows) - 1)):
            history = rows[i - config.HISTORY_DAYS + 1 : i + 1]
            current = rows[i]
            nxt = rows[i + 1]
            current_price = current.get("adj_close") or current.get("close")
            next_price = nxt.get("adj_close") or nxt.get("close")
            if not current_price or not next_price:
                continue
            next_return = (next_price / current_price) - 1.0
            split = assign_split(local_idx, total_possible)
            raw_news, retrieved_news = select_news(news_by_ticker.get(ticker, []), ticker, current["date"])
            leakage_flags = sorted({n.get("leakage_flag", "pass") for n in retrieved_news if n.get("leakage_flag")})
            sample = {
                "sample_id": f"{ticker}_{current['date']}",
                "ticker": ticker,
                "prediction_date": current["date"],
                "split": split,
                "history_window_start": history[0]["date"],
                "history_window_end": history[-1]["date"],
                "x_price": [
                    {"date": row["date"], **{feature: row.get(feature, 0.0) for feature in PRICE_FEATURES}}
                    for row in history
                ],
                "next_return": next_return,
                "candidate_news_ids": [n["news_id"] for n in raw_news],
                "retrieved_news_ids": [n["news_id"] for n in retrieved_news],
                "candidate_news": [compact_news(n, include_text=False) for n in raw_news],
                "retrieved_news": [compact_news(n, include_text=True) for n in retrieved_news],
                "news_count": len(raw_news),
                "retrieved_news_count": len(retrieved_news),
                "leakage_flag": "pass" if not leakage_flags or leakage_flags == ["pass"] else ";".join(leakage_flags),
            }
            samples.append(sample)
    samples.sort(key=lambda s: (s["ticker"], s["prediction_date"]))
    return samples


def apply_labels(samples: list[dict]) -> dict:
    for sample in samples:
        sample["label"] = fixed_label(sample["next_return"])

    train_counts = Counter(s["label"] for s in samples if s["split"] == "train")
    train_total = sum(train_counts.values())
    fixed_ok = train_total > 0 and all(train_counts.get(label, 0) / train_total >= config.MIN_TRAIN_CLASS_FRACTION for label in ["up", "down", "stable"])

    audit = {
        "initial_rule": {
            "type": "fixed_threshold",
            "up_threshold": config.FIXED_RETURN_THRESHOLD,
            "down_threshold": -config.FIXED_RETURN_THRESHOLD,
            "train_counts": dict(train_counts),
        },
        "fallback_used": not fixed_ok,
    }
    if fixed_ok:
        audit["final_rule"] = audit["initial_rule"]
        return audit

    train_returns = [s["next_return"] for s in samples if s["split"] == "train"]
    q33 = quantile(train_returns, 0.33)
    q66 = quantile(train_returns, 0.66)
    for sample in samples:
        sample["label"] = quantile_label(sample["next_return"], q33, q66)
    final_counts = Counter(s["label"] for s in samples if s["split"] == "train")
    audit["final_rule"] = {
        "type": "train_quantile",
        "q33": q33,
        "q66": q66,
        "train_counts": dict(final_counts),
    }
    return audit


def rawtext_view(sample: dict) -> dict:
    out = dict(sample)
    out["news_texts"] = [
        {
            "news_id": n.get("news_id"),
            "publish_date": n.get("publish_date"),
            "title": n.get("title"),
            "text": n.get("text_or_snippet", ""),
            "source": n.get("source"),
            "url": n.get("url"),
        }
        for n in sample["candidate_news"]
    ]
    out.pop("candidate_news", None)
    return out


def retrieved_view(sample: dict) -> dict:
    out = dict(sample)
    out["news_texts"] = [
        {
            "news_id": n.get("news_id"),
            "publish_date": n.get("publish_date"),
            "title": n.get("title"),
            "text": n.get("text", ""),
            "source": n.get("source"),
            "url": n.get("url"),
        }
        for n in sample["retrieved_news"]
    ]
    out.pop("candidate_news", None)
    return out


def structured_stub_view(sample: dict) -> dict:
    out = retrieved_view(sample)
    out["evidence_capsules"] = [
        {
            "capsule_id": f"{sample['sample_id']}_{idx}",
            "source_news_id": n.get("news_id"),
            "event_type": "unknown",
            "affected_variable": "stock_return",
            "polarity": "uncertain",
            "lag": "next_day",
            "duration": "unknown",
            "confidence": 0.0,
            "mechanism": "",
            "contradiction": "unknown",
            "leakage_check": "pass" if n.get("leakage_flag") == "pass" else "date_only_uncertain",
        }
        for idx, n in enumerate(sample["retrieved_news"])
    ]
    return out


def write_audit(samples: list[dict], label_audit: dict, dataset_audit_path: Path, audit_samples_path: Path) -> None:
    split_counts = Counter(s["split"] for s in samples)
    label_counts = Counter(s["label"] for s in samples)
    by_ticker = Counter(s["ticker"] for s in samples)
    news_counts = [s["retrieved_news_count"] for s in samples]
    leakage_bad = []
    for sample in samples:
        pred_ord = date_to_ordinal(sample["prediction_date"])
        for news in sample["retrieved_news"]:
            if date_to_ordinal(news["publish_date"]) > pred_ord:
                leakage_bad.append({"sample_id": sample["sample_id"], "news_id": news["news_id"]})

    audit = {
        "samples": len(samples),
        "split_counts": dict(split_counts),
        "label_counts": dict(label_counts),
        "rows_by_ticker": dict(by_ticker),
        "retrieved_news_count": {
            "min": min(news_counts) if news_counts else 0,
            "max": max(news_counts) if news_counts else 0,
            "mean": sum(news_counts) / len(news_counts) if news_counts else 0,
        },
        "leakage_violations": leakage_bad[:20],
        "leakage_violation_count": len(leakage_bad),
        "label_audit": label_audit,
    }
    write_json(dataset_audit_path, audit)

    random.seed(17)
    sampled = random.sample(samples, min(100, len(samples))) if samples else []
    audit_samples_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_samples_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "sample_id",
            "ticker",
            "prediction_date",
            "split",
            "label",
            "next_return",
            "retrieved_news_count",
            "first_news_title",
            "first_news_date",
            "leakage_flag",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sample in sampled:
            first = sample["retrieved_news"][0] if sample["retrieved_news"] else {}
            writer.writerow(
                {
                    "sample_id": sample["sample_id"],
                    "ticker": sample["ticker"],
                    "prediction_date": sample["prediction_date"],
                    "split": sample["split"],
                    "label": sample["label"],
                    "next_return": sample["next_return"],
                    "retrieved_news_count": sample["retrieved_news_count"],
                    "first_news_title": first.get("title", ""),
                    "first_news_date": first.get("publish_date", ""),
                    "leakage_flag": sample["leakage_flag"],
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FNSPID pilot JSONL datasets.")
    parser.add_argument("--prices", type=Path, default=config.PRICE_CLEAN_CSV)
    parser.add_argument("--news", type=Path, default=config.NEWS_CLEAN_CSV)
    parser.add_argument("--out-dir", type=Path, default=config.PROCESSED_DIR)
    args = parser.parse_args()

    out_dir = args.out_dir
    ensure_dirs(out_dir)
    if not args.prices.exists():
        raise FileNotFoundError(f"Missing {args.prices}. Run process_prices.py first.")

    prices = read_prices(args.prices)
    news = read_news(args.news)
    samples = build_base_samples(prices, news)
    label_audit = apply_labels(samples)

    write_json(out_dir / config.LABEL_AUDIT_JSON.name, label_audit)
    write_jsonl(out_dir / config.RAW_TEXT_JSONL.name, (rawtext_view(s) for s in samples))
    write_jsonl(out_dir / config.RETRIEVED_JSONL.name, (retrieved_view(s) for s in samples))
    write_jsonl(out_dir / config.STRUCTURED_STUB_JSONL.name, (structured_stub_view(s) for s in samples))
    write_audit(samples, label_audit, out_dir / config.DATASET_AUDIT_JSON.name, out_dir / config.AUDIT_SAMPLES_CSV.name)

    print(f"Wrote {len(samples)} samples to {out_dir}")


if __name__ == "__main__":
    main()
