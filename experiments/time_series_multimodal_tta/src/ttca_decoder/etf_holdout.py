"""Frozen FNSPID cross-asset panel. The CLI checks dates and stages receipts only.

Use dataset(ticker) to fit on the first 60%, with the next 20% for validation.
Call labels(ticker) only during final scoring after sealing all predictions.
These are new targets but not independent market dates. Resample dates jointly.
"""
import argparse
import csv
import hashlib
from functools import lru_cache
from io import StringIO
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ground_reader import metadata, sha
from paper_tools_cache import RUNS, read


OUT = RUNS / "fnspid_etf_holdout_w20_s2022-26"
ZIP = Path(__file__).resolve().parents[3] / "data/raw/fnspid/full_history.zip"
EARLY = RUNS / "timecap_spx_archive_2003-11_s2022-26/raw"
LATER = RUNS / "timecap_bias_transfer_1308_k32_s2022-26/raw"
FIRST, LAST = "2005-01-01", "2023-12-28"
WINDOW, N = 20, 4760
A, B = 3 * N // 5, 4 * N // 5
FUNDS = {
    "EEM": "88329dc2f39d9d85665c0e35665aa07de697f583103b3de2abffde9f0b31ffb7",
    "GLD": "d2363a6bd83fdf5956cd99f5f35497fdae83e785d75548e0b6b53e841b5a2342",
    "TLT": "15801de4daa0bb2062a7d59027a95ef69532c2105a3ada0dcfed7b5b002cebe7",
    "XLF": "dcf929df6dc5ebb0e4aeec10461429a7c1eed64b28cb35c903dd0c051e632a10",
    "XLP": "f3c87e7c1188a7205a4760f3e872789db6fc32a9a37b1d1ad04ede29cf30103b",
    "XLU": "e1cfb8e413a4aa3b37371c6377a9a4c75faaaba2a5fe9c21b8403df92fc14dbb",
    "XLV": "12136fcb6b94feb116ab59454cb6ca0a90b5a7ec66d935e7df5368768ad6a90d",
    "XLY": "37b6888c3e8ea4c61421bfef98e7570c3c99e8f0b9507a473b35d3029029bd91",
    "XLI": "3f175a019752896bb906bee37a9e18735cd14ecb24eb1755c2f46ee7538535a8",
}
TICKERS = tuple(FUNDS)
CBOE = "a4e93f89df4039a424b35cd60e90b67af5273060db827a62ff1322a4c7c474c9"
# Frozen source chunks. SPX supplies only the trading calendar, never a feature.
MARKET = {
    "^GSPC": (
        ("47ac4ae4f404356dff78aaac11c367e66664ccbb541a077a555dac9e61612988",
         "9b014d4b9bd6354e354a3ca6bc0c8324eee7115fafb23256d69e616c4a2b36c8"),
        ("b7060733378c130909cac8c717e012049a7f6d55e0e4090de65a4e462e3b7a37",
         "8717356171ed877c7ef388e66fc8c685f0f1e248dd92402da2d18a9632b4190a"),
        ("f95b59d56004c250a90ae21b55b6851b54229d210fde8b45e3aac5aedc46ae56",
         "4a412ddc2f8e81e07ab01fc10bb77e0b0d9d3b0cdf90a1017f407c576678d3d1"),
        ("f670220a07f901a4c609af65ed8a1556815b1dce111d939501a8d2684743ce7f",
         "00f1ea5bfbb741d9fcde02aadd97e523f4d36ca5cb1fcfcdb640a1da52236875")),
    "^VIX": (
        ("232e39da2112981c52c2382e93b27af18e274f41e7b27e4962f0b48f3568bf09",
         "3194d712b6558d1268317ef047476c9b97283a20e2d9207835f99a5b700647b7"),
        ("63a9c20344765b3042236daa8d323dd006f9f5c7dea2e6a8e669c118ed28a256",
         "bc5940b64a4025a888c8f8e61dd25ae26345f4c96e969cc903ef1c34c6cf6728"),
        ("16dfe2328ca04ddb6df17105ec62eb7ace0bd7e9f24cf070f045ff6f4f4699e2",
         "6e633a296bd5c2e48e71c72db1c775fde916c45e1415c46209fdf46c718c6032")),
}


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


@lru_cache(maxsize=1)
def _calendar():
    days = set()
    path = EARLY / "vix_through_2011.csv"
    _check(sha(path) == CBOE, "Cboe source changed")
    frame = pd.read_csv(path)
    vix = dict(zip(pd.to_datetime(frame.DATE, format="%m/%d/%Y").dt.strftime("%Y-%m-%d"), frame.CLOSE))
    for ticker, sources in MARKET.items():
        for i, (name, digest) in enumerate(sources):
            folder = EARLY if ticker == "^GSPC" and i == 0 else LATER
            path = folder / "market" / (name + ".json")
            _check(sha(path) == digest, "Market archive changed")
            item = read(path)["chart"]["result"][0]
            zone = "America/New_York" if ticker == "^GSPC" else "America/Chicago"
            _check(item["meta"]["symbol"] == ticker and item["meta"]["exchangeTimezoneName"] == zone,
                   "Market identity or time zone mismatch")
            dates = pd.to_datetime(item["timestamp"], unit="s", utc=True).tz_convert(zone).strftime("%Y-%m-%d")
            _check(dates.is_unique and dates.is_monotonic_increasing, "Invalid session order")
            if ticker == "^GSPC":
                days.update(d for d in dates if FIRST <= d <= LAST)
            else:
                for day, price in zip(dates, item["indicators"]["quote"][0]["close"], strict=True):
                    # Prefer the official archive through 2011, then the earliest available chunk.
                    vix.setdefault(day, price)
    dates = np.array(sorted(days))
    _check(len(dates) == N + WINDOW and dates[-1] == LAST, "Unexpected US calendar")
    values = np.array([vix[d] for d in dates[:-1]], dtype=float)
    _check(np.isfinite(values).all() and (values > 0).all(), "Missing VIX session")
    return dates, values


def _prices(ticker, begin, end):
    _check(ticker in TICKERS, "Unknown ETF")
    with ZipFile(ZIP) as archive:
        raw = archive.read(f"full_history/{ticker}.csv")
    _check(hashlib.sha256(raw).hexdigest() == FUNDS[ticker], "ETF source changed")
    rows = [(r["date"], r["close"]) for r in csv.DictReader(StringIO(raw.decode()))
            if FIRST <= r["date"] <= LAST][::-1]
    days, _ = _calendar()
    np.testing.assert_array_equal([r[0] for r in rows], days)
    p = np.array([float(r[1]) for r in rows[begin:end]])
    _check(len(p) == end - begin and np.isfinite(p).all() and (p > 0).all(), "Invalid ETF close")
    return p


def _classes(r):
    return 1 + (r > .01).astype(int) - (r < -.01).astype(int)


def dataset(ticker):
    """No test labels. x[:, -2, 1] is the prior-session VIX for a 16:00 ET cutoff."""
    days, vix = _calendar()
    prices = _prices(ticker, 0, N + WINDOW - 1)
    index = np.arange(WINDOW, WINDOW + N)[:, None] + np.arange(-WINDOW, 0)
    x = np.column_stack([prices, vix])[index]
    dates = days[WINDOW:].copy()
    cutoff = np.char.add(days[WINDOW-1:-1], "T16:00")
    ds = "finance_" + ticker
    ids = np.array([ds + "_" + day.replace("-", "") for day in dates])
    _check(x.shape == (N, WINDOW, 2) and (cutoff < dates).all(), "Window target misalignment")
    np.testing.assert_array_equal(x[1:, :-1], x[:-1, 1:])
    # Labels stop on the final validation day, before the first test outcome.
    r = prices[WINDOW:WINDOW+B] / prices[WINDOW-1:WINDOW+B-1] - 1
    y = _classes(r)
    d = SimpleNamespace(ds=ds, group="finance", k=3, x=x, dates=dates, ids=ids,
                        tr=np.arange(A), val=np.arange(A, B), test=np.arange(B, N), q=np.arange(A, N),
                        train_y=y[:A], val_y=y[A:], actual=100*r[:A])
    s = SimpleNamespace(p=np.zeros(N), events=np.zeros((N, 0)), cut=cutoff)
    return d, s


def labels(ticker):
    """Final evaluation only. Returns 952 classes in d.test order."""
    p = _prices(ticker, WINDOW + B - 1, N + WINDOW)
    return _classes(p[1:] / p[:-1] - 1)


def stage(out):
    start = monotonic()
    receipts = {}
    for ticker in TICKERS:
        d, _ = dataset(ticker)
        receipts[ticker] = dict(source=FUNDS[ticker], windows=hashlib.sha256(d.x.tobytes()).hexdigest())
    splits = {name: dict(first=d.dates[lo], last=d.dates[hi-1], rows=hi-lo)
              for name, lo, hi in [("train", 0, A), ("calibration", A, (A+B)//2),
                                   ("select", (A+B)//2, B), ("test", B, N)]}
    out.mkdir(parents=True, exist_ok=False)
    metadata(out / "inputs.json", dict(code=sha(Path(__file__)), sources=receipts, vix=CBOE,
             chunks=MARKET, splits=splits, history=WINDOW, target="close return strictly outside +/-1%",
             columns=["close", "VIX"], vix_index=-2, clock="America/New_York 16:00",
             seconds=monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    stage(parser.parse_args().out)
