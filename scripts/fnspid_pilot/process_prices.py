import argparse
import csv
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import config
from utils import ensure_dirs, parse_float, row_get, write_json


PRICE_COLUMNS = [
    "ticker",
    "date",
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


def ticker_from_member(name: str) -> str:
    stem = Path(name).stem.upper()
    if stem in config.TICKERS:
        return stem
    parts = stem.replace("-", "_").split("_")
    for part in parts:
        if part in config.TICKERS:
            return part
    return ""


def iter_zip_csv_rows(zip_path: Path):
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".csv") and not m.endswith("/")]
        for member in members:
            inferred_ticker = ticker_from_member(member)
            with zf.open(member) as raw:
                text = (line.decode("utf-8", errors="replace") for line in raw)
                reader = csv.DictReader(text)
                for row in reader:
                    ticker = row_get(row, "ticker", "symbol", "stock_symbol", "stock symbol", "name", default=inferred_ticker).upper()
                    if ticker not in config.TICKERS and inferred_ticker in config.TICKERS:
                        ticker = inferred_ticker
                    if ticker in config.TICKERS:
                        yield ticker, row


def clean_price_rows(zip_path: Path) -> list[dict]:
    by_ticker = defaultdict(dict)
    for ticker, row in iter_zip_csv_rows(zip_path):
        date = row_get(row, "date", "Date")
        if not date:
            continue
        date = date[:10]
        close = parse_float(row_get(row, "close", "Close"))
        adj_close = parse_float(row_get(row, "adj_close", "Adj Close", "Adj_Close", "adjusted_close"), default=close)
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

    output = []
    for ticker in config.TICKERS:
        rows = sorted(by_ticker[ticker].values(), key=lambda r: r["date"])
        returns = []
        volumes = []
        prev = None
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
            output.append(row)
    return output


def write_prices(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PRICE_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in PRICE_COLUMNS})


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean FNSPID stock prices for the pilot tickers.")
    parser.add_argument("--price-zip", type=Path, default=config.PRICE_ZIP)
    parser.add_argument("--out", type=Path, default=config.PRICE_CLEAN_CSV)
    args = parser.parse_args()

    ensure_dirs(args.out.parent)
    if not args.price_zip.exists():
        raise FileNotFoundError(f"Missing {args.price_zip}. Run download_data.py first.")

    rows = clean_price_rows(args.price_zip)
    write_prices(rows, args.out)

    counts = {ticker: 0 for ticker in config.TICKERS}
    for row in rows:
        counts[row["ticker"]] += 1
    write_json(args.out.parent / "price_audit.json", {"rows": len(rows), "rows_by_ticker": counts})
    print(f"Wrote {args.out} with {len(rows)} rows")


if __name__ == "__main__":
    main()

