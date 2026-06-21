from __future__ import annotations

import argparse
import json
import random
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    from .common import (
        AUDIT_JSON,
        DEFAULT_LIMIT_PER_TICKER,
        DEFAULT_LOOKBACK_DAYS,
        DEFAULT_TICKERS,
        FNSPID_NEWS_CSV,
        FNSPID_PRICE_ZIP,
        IC_JSONL,
        RAW_JSONL,
        SE_JSONL,
        date_to_ordinal,
        load_news_rows,
        load_price_rows,
        soft_label_text,
        split_label_from_return,
        write_json,
        write_jsonl,
    )
except ImportError:
    from common import (
        AUDIT_JSON,
        DEFAULT_LIMIT_PER_TICKER,
        DEFAULT_LOOKBACK_DAYS,
        DEFAULT_TICKERS,
        FNSPID_NEWS_CSV,
        FNSPID_PRICE_ZIP,
        IC_JSONL,
        RAW_JSONL,
        SE_JSONL,
        date_to_ordinal,
        load_news_rows,
        load_price_rows,
        soft_label_text,
        split_label_from_return,
        write_json,
        write_jsonl,
    )

PRICE_FEATURES = (
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "return_1d",
    "volatility_5d",
    "volume_zscore_20d",
)


def parse_tickers(text: str) -> tuple[str, ...]:
    tickers = tuple(t.strip().upper() for t in text.split(",") if t.strip())
    if not tickers:
        raise ValueError("At least one ticker is required.")
    return tickers


def split_for_index(index: int, total: int, train_frac: float = 0.7, val_frac: float = 0.1) -> str:
    frac = index / max(total, 1)
    if frac < train_frac:
        return "train"
    if frac < train_frac + val_frac:
        return "val"
    return "test"


def split_quota(limit: int, split_name: str, train_frac: float, val_frac: float) -> int:
    train_quota = max(1, int(limit * train_frac))
    val_quota = max(1, int(limit * val_frac))
    test_quota = max(1, limit - train_quota - val_quota)
    if split_name == "train":
        return train_quota
    if split_name == "val":
        return val_quota
    return test_quota


def build_price_index(rows: list[dict]) -> tuple[list[str], dict[str, int]]:
    dates = [row["date"] for row in rows]
    index = {row["date"]: idx for idx, row in enumerate(rows)}
    return dates, index


def floor_price_index(sorted_dates: list[str], price_index: dict[str, int], target_date: str) -> int | None:
    if not sorted_dates:
        return None
    target_ord = date_to_ordinal(target_date)
    ordinals = [date_to_ordinal(date) for date in sorted_dates]
    pos = bisect_right(ordinals, target_ord) - 1
    if pos < 0:
        return None
    date = sorted_dates[pos]
    return price_index.get(date)


def select_news(news_rows: list[dict], prediction_date: str, lookback_days: int, max_news: int, news_cutoff: str) -> list[dict]:
    pred_ord = date_to_ordinal(prediction_date)
    start_ord = pred_ord - lookback_days
    if news_cutoff == "previous_day":
        end_ord = pred_ord - 1
    else:
        end_ord = pred_ord
    candidates = [row for row in news_rows if start_ord <= date_to_ordinal(row["publish_date"]) <= end_ord]
    candidates.sort(
        key=lambda row: (
            date_to_ordinal(row["publish_date"]),
            len(row.get("text", "")),
            len(row.get("title", "")),
        ),
        reverse=True,
    )
    return candidates[:max_news]


def price_window(rows: list[dict], start: int, end: int) -> list[dict]:
    out = []
    for row in rows[start:end]:
        item = {"date": row["date"]}
        for feature in PRICE_FEATURES:
            value = row.get(feature)
            item[feature] = 0.0 if value is None else float(value)
        out.append(item)
    return out


def make_sample(ticker: str, rows: list[dict], i: int, split: str, news_rows: list[dict], args) -> dict | None:
    current = rows[i]
    nxt = rows[i + 1]
    current_price = current.get("adj_close") or current.get("close")
    next_price = nxt.get("adj_close") or nxt.get("close")
    if not current_price or not next_price:
        return None
    next_return = (next_price / current_price) - 1.0
    label, label_id = split_label_from_return(next_return, threshold=args.return_threshold)
    retrieved_news = select_news(news_rows, current["date"], args.lookback_days, args.max_news, args.news_cutoff)
    if args.require_news and not retrieved_news:
        return None

    return {
        "sample_id": f"{ticker}_{current['date']}",
        "ticker": ticker,
        "prediction_date": current["date"],
        "split": split,
        "history_window_start": rows[i - args.history_days + 1]["date"],
        "history_window_end": current["date"],
        "x_price": price_window(rows, i - args.history_days + 1, i + 1),
        "next_return": float(next_return),
        "label": label,
        "label_id": int(label_id),
        "label_text": soft_label_text(label_id),
        "news_texts": [
            {
                "news_id": item["news_id"],
                "publish_date": item["publish_date"],
                "publish_datetime": item.get("publish_datetime", ""),
                "time_precision": item.get("time_precision", ""),
                "title": item.get("title", ""),
                "text": item.get("text", ""),
                "text_source": item.get("text_source", ""),
                "source": item.get("source", ""),
                "url": item.get("url", ""),
            }
            for item in retrieved_news
        ],
        "retrieved_news_count": len(retrieved_news),
    }


def build_samples(args) -> list[dict]:
    tickers = parse_tickers(args.tickers)
    prices = load_price_rows(Path(args.price_zip), tickers)
    news = load_news_rows(Path(args.news_csv), tickers, max_rows=args.news_max_rows)
    samples = []
    for ticker in tickers:
        rows = prices.get(ticker, [])
        sorted_dates, price_index = build_price_index(rows)
        usable = max(len(rows) - args.history_days - 1, 0)
        ticker_samples = []
        news_rows = news.get(ticker, [])
        already_limited = False
        if args.anchor_mode == "price":
            if args.sample_strategy == "recent" and args.limit_per_ticker is not None:
                for i in range(len(rows) - 2, args.history_days - 2, -1):
                    sample = make_sample(ticker, rows, i, "pending", news_rows, args)
                    if sample is not None:
                        ticker_samples.append(sample)
                    if len(ticker_samples) >= args.limit_per_ticker:
                        break
                ticker_samples.sort(key=lambda s: s["prediction_date"])
                already_limited = True
            else:
                for i in range(args.history_days - 1, max(len(rows) - 1, args.history_days - 1)):
                    sample = make_sample(ticker, rows, i, "pending", news_rows, args)
                    if sample is not None:
                        ticker_samples.append(sample)
            for local_idx, sample in enumerate(ticker_samples):
                sample["split"] = split_for_index(
                    local_idx,
                    max(len(ticker_samples), 1),
                    args.train_frac,
                    args.val_frac,
                )
        else:
            anchors = []
            for idx, item in enumerate(news_rows):
                anchor = floor_price_index(sorted_dates, price_index, item["publish_date"])
                if anchor is None or anchor < args.history_days - 1 or anchor >= len(rows) - 1:
                    continue
                anchors.append((item["publish_date"], idx, anchor))
            anchors.sort(key=lambda item: (item[0], item[1]))

            seen_dates: set[str] = set()
            for local_idx, (_news_date, _news_idx, i) in enumerate(anchors):
                current_date = rows[i]["date"]
                if current_date in seen_dates:
                    continue
                seen_dates.add(current_date)
                split = split_for_index(local_idx, max(len(anchors), 1), args.train_frac, args.val_frac)
                sample = make_sample(ticker, rows, i, split, news_rows, args)
                if sample is not None:
                    ticker_samples.append(sample)
        if args.limit_per_ticker is not None and not already_limited:
            rng = random.Random(args.seed)
            by_split = {name: [s for s in ticker_samples if s["split"] == name] for name in ("train", "val", "test")}
            limited = []
            for split_name, rows_for_split in by_split.items():
                rows_for_split.sort(key=lambda s: s["prediction_date"])
                quota = split_quota(args.limit_per_ticker, split_name, args.train_frac, args.val_frac)
                if args.sample_strategy == "recent":
                    limited.extend(rows_for_split[-quota:])
                else:
                    picked = rows_for_split[:]
                    rng.shuffle(picked)
                    limited.extend(sorted(picked[:quota], key=lambda s: s["prediction_date"]))
            ticker_samples = sorted(limited, key=lambda s: s["prediction_date"])
        samples.extend(ticker_samples)
    samples.sort(key=lambda s: (s["ticker"], s["prediction_date"]))
    return samples


def price_context(sample: dict) -> str:
    rows = sample["x_price"]
    keys = ("return_1d", "volatility_5d", "volume_zscore_20d", "adj_close")
    lines = [f"Ticker: {sample['ticker']}", f"Prediction date: {sample['prediction_date']}"]
    for key in keys:
        values = "|".join(f"{float(row.get(key, 0.0)):.4f}" for row in rows)
        lines.append(f"{key}: {values}")
    return "\n".join(lines)


def news_context(sample: dict, max_chars: int = 700) -> str:
    chunks = []
    for idx, item in enumerate(sample.get("news_texts", []), start=1):
        body = item.get("text", "")[:max_chars]
        chunks.append(
            f"News #{idx} date={item.get('publish_date', '')} source={item.get('source', '')}\n"
            f"Title: {item.get('title', '')}\n"
            f"Body: {body}"
        )
    return "\n\n".join(chunks) if chunks else "No retrieved news in the lookback window."


def ic_view(sample: dict) -> dict:
    context_text = "\n\n".join(
        [
            price_context(sample),
            news_context(sample),
        ]
    )
    return {
        "sample_id": sample["sample_id"],
        "ticker": sample["ticker"],
        "prediction_date": sample["prediction_date"],
        "split": sample["split"],
        "label": sample["label"],
        "label_id": sample["label_id"],
        "context_text": context_text,
        "price_context": price_context(sample),
        "news_context": news_context(sample),
        "retrieved_news_count": sample["retrieved_news_count"],
    }


def evidence_rows(sample: dict) -> list[dict]:
    rows = sample["x_price"]
    returns = np.asarray([float(row.get("return_1d", 0.0) or 0.0) for row in rows], dtype=np.float64)
    vol = np.asarray([float(row.get("volatility_5d", 0.0) or 0.0) for row in rows], dtype=np.float64)
    volume_z = np.asarray([float(row.get("volume_zscore_20d", 0.0) or 0.0) for row in rows], dtype=np.float64)
    close = np.asarray([float(row.get("adj_close", 0.0) or row.get("close", 0.0) or 0.0) for row in rows], dtype=np.float64)
    news_count = float(sample.get("retrieved_news_count", 0))

    total_return = float(close[-1] / close[0] - 1.0) if close[0] else 0.0
    recent_return = float(np.nansum(returns[-5:]))
    vol_level = "high" if float(np.nanmean(vol[-5:])) > float(np.nanmean(vol) + np.nanstd(vol)) else "mid"
    volume_level = "high" if float(volume_z[-1]) > 1.0 else "low" if float(volume_z[-1]) < -1.0 else "mid"
    news_level = "high" if news_count >= 5 else "mid" if news_count >= 2 else "low"

    def trend(delta: float, eps: float = 1e-4) -> str:
        if delta > eps:
            return "rising"
        if delta < -eps:
            return "falling"
        return "stable"

    return [
        {
            "feature": "price_momentum_20d",
            "level": "high" if total_return > 0.02 else "low" if total_return < -0.02 else "mid",
            "trend": trend(total_return),
            "value": round(total_return, 6),
            "support": "up" if total_return > 0.01 else "down" if total_return < -0.01 else "stable",
            "strength": "high" if abs(total_return) > 0.05 else "medium" if abs(total_return) > 0.02 else "low",
        },
        {
            "feature": "price_momentum_5d",
            "level": "high" if recent_return > 0.01 else "low" if recent_return < -0.01 else "mid",
            "trend": trend(recent_return),
            "value": round(recent_return, 6),
            "support": "up" if recent_return > 0.005 else "down" if recent_return < -0.005 else "stable",
            "strength": "high" if abs(recent_return) > 0.03 else "medium" if abs(recent_return) > 0.01 else "low",
        },
        {
            "feature": "volatility_5d",
            "level": vol_level,
            "trend": trend(float(vol[-1] - vol[0])),
            "value": round(float(vol[-1]), 6),
            "support": "down" if vol_level == "high" else "stable",
            "strength": "medium" if vol_level == "high" else "low",
        },
        {
            "feature": "volume_zscore_20d",
            "level": volume_level,
            "trend": trend(float(volume_z[-1] - volume_z[0]), eps=0.1),
            "value": round(float(volume_z[-1]), 6),
            "support": "up" if volume_level == "high" and recent_return > 0 else "down" if volume_level == "high" and recent_return < 0 else "stable",
            "strength": "medium" if volume_level == "high" else "low",
        },
        {
            "feature": "news_attention",
            "level": news_level,
            "trend": "stable",
            "value": news_count,
            "support": "stable",
            "strength": "medium" if news_level == "high" else "low",
        },
    ]


def se_view(sample: dict) -> dict:
    out = dict(sample)
    out["evidence_state"] = {
        "schema_version": "fnspid_v1",
        "dataset": "fnspid_subset",
        "sample_id": sample["sample_id"],
        "task": "next_day_stock_direction",
        "evidence": evidence_rows(sample),
        "uncertainty": "medium" if sample["retrieved_news_count"] else "high",
    }
    return out


def audit(samples: list[dict], args) -> dict:
    return {
        "samples": len(samples),
        "tickers": parse_tickers(args.tickers),
        "price_zip": str(Path(args.price_zip)),
        "news_csv": str(Path(args.news_csv)),
        "history_days": args.history_days,
        "lookback_days": args.lookback_days,
        "max_news": args.max_news,
        "news_cutoff": args.news_cutoff,
        "anchor_mode": args.anchor_mode,
        "return_threshold": args.return_threshold,
        "split_fractions": {
            "train": args.train_frac,
            "val": args.val_frac,
            "test": 1.0 - args.train_frac - args.val_frac,
        },
        "limit_per_ticker": args.limit_per_ticker,
        "require_news": args.require_news,
        "split_counts": dict(Counter(s["split"] for s in samples)),
        "label_counts": dict(Counter(s["label"] for s in samples)),
        "rows_by_ticker": dict(Counter(s["ticker"] for s in samples)),
        "news_count": {
            "min": min((s["retrieved_news_count"] for s in samples), default=0),
            "max": max((s["retrieved_news_count"] for s in samples), default=0),
            "mean": float(np.mean([s["retrieved_news_count"] for s in samples])) if samples else 0.0,
        },
        "news_empty_text_count": sum(
            1
            for sample in samples
            for news in sample.get("news_texts", [])
            if not str(news.get("text", "")).strip()
        ),
        "news_text_source_counts": dict(
            Counter(
                news.get("text_source", "unknown")
                for sample in samples
                for news in sample.get("news_texts", [])
            )
        ),
        "news_same_day_count": sum(
            1
            for sample in samples
            for news in sample.get("news_texts", [])
            if news.get("publish_date") == sample.get("prediction_date")
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Build a small FNSPID subset for separate IC-only and SE-only experiments.")
    parser.add_argument("--price_zip", default=str(FNSPID_PRICE_ZIP))
    parser.add_argument("--news_csv", default=str(FNSPID_NEWS_CSV))
    parser.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    parser.add_argument("--history_days", type=int, default=20)
    parser.add_argument("--lookback_days", type=int, default=DEFAULT_LOOKBACK_DAYS)
    parser.add_argument("--max_news", type=int, default=5)
    parser.add_argument("--news_cutoff", choices=["include_same_day", "previous_day"], default="include_same_day")
    parser.add_argument("--anchor_mode", choices=["news", "price"], default="news")
    parser.add_argument("--return_threshold", type=float, default=0.005)
    parser.add_argument("--train_frac", type=float, default=0.7)
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--limit_per_ticker", type=int, default=DEFAULT_LIMIT_PER_TICKER)
    parser.add_argument("--news_max_rows", type=int, default=200000)
    parser.add_argument("--sample_strategy", choices=["recent", "random"], default="recent")
    parser.add_argument("--require_news", action="store_true", default=True)
    parser.add_argument("--allow_no_news", action="store_false", dest="require_news")
    parser.add_argument("--raw_out", default=str(RAW_JSONL))
    parser.add_argument("--ic_out", default=str(IC_JSONL))
    parser.add_argument("--se_out", default=str(SE_JSONL))
    parser.add_argument("--audit_out", default=str(AUDIT_JSON))
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.train_frac <= 0 or args.val_frac <= 0 or args.train_frac + args.val_frac >= 1:
        raise ValueError("--train_frac and --val_frac must be positive and sum to less than 1.")
    random.seed(args.seed)
    samples = build_samples(args)
    if not samples:
        raise RuntimeError("No FNSPID subset samples were built. Try --allow_no_news or a larger --news_max_rows.")

    write_jsonl(Path(args.raw_out), samples)
    write_jsonl(Path(args.ic_out), (ic_view(sample) for sample in samples))
    write_jsonl(Path(args.se_out), (se_view(sample) for sample in samples))
    report = audit(samples, args)
    report["outputs"] = {
        "raw": str(Path(args.raw_out)),
        "incontext": str(Path(args.ic_out)),
        "structured": str(Path(args.se_out)),
        "audit": str(Path(args.audit_out)),
    }
    write_json(Path(args.audit_out), report)
    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
