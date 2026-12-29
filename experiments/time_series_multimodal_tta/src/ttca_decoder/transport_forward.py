"""Build unlabeled market windows for two further periods on the US calendar.

The CLI only stages or verifies inputs. Final evaluation may call outcomes after
locking all forecasts. Each period has independent lookbacks and ETF joins.
"""
import argparse
from pathlib import Path
from time import monotonic
from urllib.parse import quote

import numpy as np
import pandas as pd

import transport_later as later
from ground_reader import metadata, publish, sha
from paper_agent import execute
from paper_tools_cache import ROOT, RUNS, get, read
from transport_later import _require

OUT = RUNS / "timecap_transport_forward_k32_s2022-26"
PERIODS = (("gap", "2024-01-02", "2024-09-30", 188),
           ("future", "2025-10-01", "2026-09-30", 251))
MARKETS = ("^GSPC", "^VIX", "^N225", "^FTSE", "GC=F", "CL=F", "EURUSD=X", "JPY=X", "CNY=X")
ZONES = ("America/New_York", "America/Chicago", "Asia/Tokyo", "Europe/London",
         "America/New_York", "America/New_York", "Europe/London", "Europe/London", "Europe/London")
TYPES = ("INDEX",) * 4 + ("FUTURE",) * 2 + ("CURRENCY",) * 3
FIRST, LAST = "2023-11-01", PERIODS[-1][2]


def _series(out, col, offline):
    """Use the same padded Yahoo request as paper_tools, accepting its known JPY alias."""
    name = MARKETS[col]
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + quote(name, safe="")
    epoch = lambda day, shift: int((pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=shift)).timestamp())
    params = dict(period1=epoch(FIRST, -1), period2=epoch(LAST, 2), interval="1d")
    path, receipt = get(out / "raw/market", url, params, "json", offline)
    obj = read(path)["chart"]["result"][0]
    meta = obj["meta"]
    allowed = {name, "USDJPY=X"} if name == "JPY=X" else {name}
    _require(meta["symbol"] in allowed and meta["exchangeTimezoneName"] == ZONES[col]
             and meta["instrumentType"] == TYPES[col], f"Unexpected instrument for {name}")
    stamps = pd.to_datetime(obj["timestamp"], unit="s", utc=True).tz_convert(ZONES[col])
    series = pd.Series(obj["indicators"]["quote"][0]["close"],
                       index=stamps.tz_localize(None).normalize(), name=name).dropna()
    series = series.loc[FIRST:LAST]
    _require(series.index.is_unique and series.index.is_monotonic_increasing and
             np.isfinite(series).all() and series.gt(0).all(), f"Invalid market sessions for {name}")
    _require(series.index[0] == pd.Timestamp(FIRST) and series.index[-1] == pd.Timestamp(LAST),
             f"Incomplete source history for {name}")
    return series, dict(receipt, symbol=meta["symbol"], clock=ZONES[col], rows=len(series))


def _windows(panel):
    dates, ends, windows, periods = [], [], [], []
    values = panel.to_numpy(dtype=float)
    day = panel.index.strftime("%Y-%m-%d").to_numpy(str)
    for name, start, stop, count in PERIODS:
        ix = np.flatnonzero((day >= start) & (day <= stop))
        _require(len(ix) == count and day[ix[0]] == start and day[ix[-1]] == stop and ix[0] >= 20,
                 f"Missing US sessions or history in {name}")
        dates.append(day[ix])
        ends.append(day[ix - 1])
        periods.append(np.repeat(name, len(ix)))
        windows.append(values[ix[:, None] + np.arange(-20, 0)])
        np.testing.assert_array_equal(windows[-1][:-1, 1:], windows[-1][1:, :-1])
        np.testing.assert_array_equal(ends[-1][1:], dates[-1][:-1])
    return tuple(np.concatenate(items) for items in (dates, ends, windows, periods))


def _stamp(folder, name, arrays, info, start):
    path = folder / (name + ".npz")
    record = path.with_suffix(".json")
    if path.exists():
        with np.load(path, allow_pickle=False) as stored:
            _require(set(stored.files) == set(arrays), "Unexpected staged columns")
            for key, value in arrays.items():
                np.testing.assert_array_equal(stored[key], value)
    else:
        publish(path, lambda f: np.savez_compressed(f, **arrays))
    rec = dict(info, dataset=name, sha256=sha(path), rows=len(arrays["ids"]),
               code=sha(Path(__file__)), helper=sha(Path(later.__file__)),
               periods=[list(p) for p in PERIODS])
    if record.exists():
        old = read(record)
        _require(all(old[k] == v for k, v in rec.items()), f"Changed input receipt for {name}")
    else:
        metadata(record, dict(rec, seconds=monotonic() - start))
    return rec


def stage(src: Path, out: Path, offline=False):
    """Rebuild both period inputs and compare with any already sealed files."""
    folder = out / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    series, receipts = zip(*[_series(out, col, offline) for col in range(len(MARKETS))])
    panel = pd.concat(series, axis=1).sort_index().ffill().loc[series[0].index].dropna()
    np.testing.assert_array_equal(panel.columns, MARKETS)
    dates, ends, x, period = _windows(panel)
    cutoff = np.char.add(ends, "T16:00")
    _require((dates[1:] > dates[:-1]).all() and (cutoff < dates).all() and
             x.shape == (len(dates), 20, 9) and np.isfinite(x).all(), "Invalid history")
    common = dict(ids=later._ids("finance", dates), days=dates.astype("datetime64[D]"),
                  windows=x, window_end=ends.astype("datetime64[D]"))
    shared = _stamp(folder, "finance", common, dict(columns=list(MARKETS),
                    sources=list(receipts), calendar="US trading days, prior value on foreign holidays"), start)
    print("finance", len(dates), x.shape, shared["sha256"], flush=True)
    for ds in later.PLANS:
        start = monotonic()
        plans = list(later._requests(src, ds))
        returns, stamps, sources = [], [], []
        for request in plans:
            span = np.array([str(np.datetime64(FIRST) + np.timedelta64(10, "D")), ends[-1]])
            frame, rec = execute(out, ds, request, span, offline)
            _require(rec["ticker"] == request["code"] and rec["currency"] == "USD" and
                     rec["clock"] == "America/New_York" and rec["instrument"] == "ETF",
                     "Wrong ETF identity or exchange clock")
            np.testing.assert_array_equal(frame.date.to_numpy(str),
                                          series[0].index[:-1].strftime("%Y-%m-%d").to_numpy(str))
            # Do not compute a cross-gap change from September 2024 to September 2025.
            result = [later._returns(frame, ends[period == label]) for label, *_ in PERIODS]
            returns.append(np.concatenate([r[0] for r in result]))
            stamps.append(np.concatenate([r[1] for r in result]))
            sources.append(rec["sources"][0])
        issued = np.stack(stamps, axis=1)
        _require((issued <= cutoff[:, None]).all(), "Late ETF quote")
        events, pivot = later._features(ds, x, returns, [p["role"] for p in plans])
        data = dict(ids=later._ids(ds, dates), dates=dates, x=x, events=events, pivot=pivot,
                    cutoff=cutoff, issued=issued, period=period)
        info = dict(inputs=shared["sha256"], plan=later.PLANS[ds], requests=plans, sources=sources,
                    clock="America/New_York", convention="Unadjusted ETF close at 16:00 local time")
        rec = _stamp(folder, ds, data, info, start)
        print(ds, len(dates), events.shape, rec["sha256"], flush=True)


def outcomes(out: Path, ds: str):
    """Final evaluation only. Reuse the locally pinned US or Japanese index."""
    col = later.INDEX[ds][0]
    path = out / "inputs" / (ds + ".npz")
    common = path.with_name("finance.npz")
    rec = read(path.with_suffix(".json"))
    inputs = read(common.with_suffix(".json"))
    _require(rec["dataset"] == ds and sha(path) == rec["sha256"] and
             rec["inputs"] == sha(common) == inputs["sha256"] and
             rec["code"] == sha(Path(__file__)) == inputs["code"] and
             rec["helper"] == sha(Path(later.__file__)), "Changed inputs or program")
    series, receipt = _series(out, col, offline=True)
    _require(receipt == inputs["sources"][col], "Changed index archive")
    with np.load(common, allow_pickle=False) as f, np.load(path, allow_pickle=False) as z:
        dates, ends = f["days"].astype(str), f["window_end"].astype(str)
        previous = f["windows"][:, -1, col]
        np.testing.assert_array_equal(dates, z["dates"])
        np.testing.assert_array_equal(z["ids"], later._ids(ds, dates))
        np.testing.assert_array_equal(z["x"], f["windows"])
        period = z["period"]
    labels = np.full(len(dates), -1, dtype=int)
    for tag, first, last, n in PERIODS:
        ix = period == tag
        _require(ix.sum() == n and dates[ix][0] == first and dates[ix][-1] == last,
                 f"Changed dates in {tag}")
        changes = later._session_changes(series, ends[ix], dates[ix], previous[ix], col == 2)
        labels[ix] = later._labels(changes)
    _require((labels >= 0).all(), "Unassigned market session")
    return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=ROOT.parent)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    stage(args.src, args.out, args.offline)
