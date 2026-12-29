"""Stage 2012–2018 US-session histories, without labels or scores.

The CLI only prepares inputs. Use outcomes(out, ds, "trainval") for development.
Access "test" or "all" only after the corresponding predictions have been frozen.
"""

import argparse
import hashlib
from pathlib import Path
from time import monotonic
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from pandas.tseries import holiday as h

import paper_agent
import transport_later as later
from ground_reader import metadata, publish, sha
from paper_tools_cache import ROOT, RUNS, get, read
from transport_forward import MARKETS, TYPES, ZONES
from transport_later import _require

OUT = RUNS / "timecap_bias_archive_k32_s2022-26"
FIRST, LAST = "2011-11-01", "2018-12-31"
YEAR_COUNTS = (250, 252, 252, 252, 252, 251, 251)
N = sum(YEAR_COUNTS)
A, B = 3 * N // 5, 4 * N // 5
SPLITS = dict(train=(0, A), val=(A, B), trainval=(0, B), test=(B, N), all=(0, N))
JP_URL = "https://www8.cao.go.jp/chosei/shukujitsu/syukujitsu.csv"
JP_CALENDAR = "https://www.jpx.co.jp/english/equities/trading/domestic/01.html"
US_SPECIAL = "https://datashop.cboe.com/faqs"


def _calendar(out, offline):
    weekdays = pd.bdate_range(FIRST, LAST)
    rules = [
        h.Holiday("New Year", month=1, day=1, observance=h.sunday_to_monday),
        h.USMartinLutherKingJr, h.USPresidentsDay, h.GoodFriday, h.USMemorialDay,
        h.Holiday("Independence", month=7, day=4, observance=h.nearest_workday),
        h.USLaborDay, h.USThanksgivingDay,
        h.Holiday("Christmas", month=12, day=25, observance=h.nearest_workday),
    ]
    regular = h.AbstractHolidayCalendar(rules=rules).holidays(FIRST, LAST)
    # Hurricane Sandy and the national day of mourning for President G.H.W. Bush.
    special = pd.to_datetime(["2012-10-29", "2012-10-30", "2018-12-05"])
    us = weekdays.difference(regular.union(special))
    _require(tuple((us.year == y).sum() for y in range(2011, 2019)) == (42, *YEAR_COUNTS),
             "US calendar session count changed")

    path = out / "raw/japan.csv"
    if not path.exists():
        if offline:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(JP_URL, timeout=30, allow_redirects=False)
        response.raise_for_status()
        publish(path, lambda f: f.write(response.content))
    table = pd.read_csv(path, encoding="cp932")
    holidays = pd.to_datetime(table.iloc[:, 0], format="%Y/%m/%d")
    # The full Cabinet Office file grows each year. Pin only the dates in use.
    local = holidays[(holidays >= FIRST) & (holidays <= LAST)].sort_values()
    key = hashlib.sha256("\n".join(local.dt.strftime("%Y-%m-%d")).encode()).hexdigest()
    _require(key == "c0ad280559fe2bbea1f13c1a0e72c51a09c98749690360415b8eaacb7cad3590", "Japanese holidays changed")
    closed = weekdays.strftime("%m-%d").isin(["01-02", "01-03", "12-31"])
    jp = weekdays[~closed].difference(holidays)
    info = dict(jp_source=JP_URL, jp_file_sha256=sha(path), jp_date_sha256=key, jp_rules=JP_CALENDAR,
                us_special=US_SPECIAL, us_extra_closures=special.strftime("%Y-%m-%d").tolist())
    return us, jp, info


def _series(out, col, offline, us, jp):
    ticker = MARKETS[col]
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + quote(ticker, safe="")

    def epoch(day, shift):
        return int((pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=shift)).timestamp())

    params = dict(period1=epoch(FIRST, -1), period2=epoch(LAST, 2), interval="1d")
    path, receipt = get(out / "raw/market", url, params, "json", offline)
    obj = read(path)["chart"]["result"][0]
    meta = obj["meta"]
    allowed = {ticker, "USDJPY=X"} if ticker == "JPY=X" else {ticker}
    _require(meta["symbol"] in allowed and meta["exchangeTimezoneName"] == ZONES[col]
             and meta["instrumentType"] == TYPES[col], f"Unexpected series for {ticker}")
    times = pd.to_datetime(obj["timestamp"], unit="s", utc=True).tz_convert(ZONES[col])
    series = pd.Series(obj["indicators"]["quote"][0]["close"],
                       index=times.tz_localize(None).normalize(), name=ticker).dropna().loc[FIRST:LAST]
    _require(series.index.is_monotonic_increasing and series.index.is_unique and
             np.isfinite(series).all() and series.gt(0).all(), f"Invalid raw series for {ticker}")
    excluded = []
    if col in (0, 1):
        pd.testing.assert_index_equal(series.index, us)
    elif col == 2:
        # Yahoo includes a bar on Marine Day 2018. Never treat a public holiday
        # as a Tokyo session, never fill a missing *open* Tokyo session.
        excluded = series.index.difference(jp).strftime("%Y-%m-%d").tolist()
        _require(set(excluded) <= {"2018-07-16"}, "Unexpected Tokyo holiday quote")
        _require(jp.difference(series.index).empty, "Missing Tokyo trading day")
        series = series.loc[jp]
    else:
        _require(series.index[0] == us[0] and series.index[-1] == us[-1],
                 f"Incomplete source coverage for {ticker}")
    rec = dict(receipt, symbol=meta["symbol"], clock=ZONES[col], rows=len(series),
               removed_non_sessions=excluded)
    return series, rec


def _stamp(folder, name, arrays, info, start):
    path = folder / (name + ".npz")
    record = path.with_suffix(".json")
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            _require(set(z.files) == set(arrays), "Unexpected staged columns")
            for k, v in arrays.items():
                np.testing.assert_array_equal(z[k], v)
    else:
        publish(path, lambda f: np.savez_compressed(f, **arrays))
    rec = dict(info, dataset=name, rows=N, sha256=sha(path), code=sha(Path(__file__)),
               helper=sha(Path(later.__file__)), agent=sha(Path(paper_agent.__file__)))
    if record.exists():
        old = read(record)
        _require(all(old[k] == v for k, v in rec.items()), f"Changed input receipt for {name}")
    else:
        metadata(record, dict(rec, seconds=monotonic() - start))
    return rec


def stage(src: Path, out: Path, offline=False):
    start = monotonic()
    folder = out / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    us, jp, calendar = _calendar(out, offline)
    series, receipts = zip(*[_series(out, i, offline, us, jp) for i in range(len(MARKETS))])
    # Preserve foreign trading days that fall on US holidays before aligning.
    panel = pd.concat(series, axis=1).sort_index().ffill().loc[us]
    np.testing.assert_array_equal(panel.columns, MARKETS)
    ix = np.flatnonzero(us.year >= 2012)
    _require(len(ix) == N and ix[0] >= 30, "Insufficient warmup or history")
    x = panel.to_numpy(dtype=float)[ix[:, None] + np.arange(-20, 0)]
    days = us.strftime("%Y-%m-%d").to_numpy(str)
    dates, ends = days[ix], days[ix - 1]
    period = us[ix].strftime("%Y").to_numpy(str)
    cutoff = np.char.add(ends, "T16:00")
    japan_open = us[ix].isin(jp)
    # Tokyo can trade zero, one or several times between two US-session dates.
    positions = jp.searchsorted(us, side="right")
    japan_sessions = positions[ix] - positions[ix - 1]
    np.testing.assert_array_equal(ends[1:], dates[:-1])
    np.testing.assert_array_equal(x[:-1, 1:], x[1:, :-1])
    _require((cutoff < dates).all() and np.isfinite(x).all() and x.shape == (N, 20, 9)
             and (japan_sessions >= japan_open).all(), "Invalid date alignment")
    periods = [[str(y), dates[period == str(y)][0], dates[period == str(y)][-1], n]
               for y, n in enumerate(YEAR_COUNTS, start=2012)]
    splits = {k: dict(begin=a, stop=b, first=dates[a], last=dates[b-1],
                      japan_closed=int((~japan_open[a:b]).sum()),
                      japan_zero_sessions=int((japan_sessions[a:b] == 0).sum()),
                      japan_multi_sessions=int((japan_sessions[a:b] > 1).sum()))
              for k, (a, b) in SPLITS.items()}
    common = dict(ids=later._ids("finance", dates), days=dates.astype("datetime64[D]"),
                  windows=x, window_end=ends.astype("datetime64[D]"))
    info = dict(columns=list(MARKETS), sources=list(receipts), calendar=calendar, periods=periods,
                splits=splits, warmup=int(ix[0]), alignment="Local date, carry forward to US sessions")
    shared = _stamp(folder, "finance", common, info, start)
    print("finance", x.shape, shared["sha256"], flush=True)
    for ds in later.PLANS:
        start = monotonic()
        plans = list(later._requests(src, ds))
        returns, stamps, sources = [], [], []
        for request in plans:
            span = np.array([str(np.datetime64(FIRST) + np.timedelta64(10, "D")), ends[-1]])
            frame, rec = paper_agent.execute(out, ds, request, span, offline)
            _require(rec["ticker"] == request["code"] and rec["currency"] == "USD" and
                     rec["clock"] == "America/New_York" and rec["instrument"] == "ETF",
                     "Wrong ETF identity or clock")
            np.testing.assert_array_equal(frame.date.to_numpy(str), days[:-1])
            _require(frame.valid.all(), "Missing ETF close")
            value, stamp = later._returns(frame, ends)
            returns.append(value)
            stamps.append(stamp)
            sources.append(rec["sources"][0])
        issued = np.stack(stamps, axis=1)
        _require((issued == cutoff[:, None]).all(), "Misaligned ETF quote")
        events, pivot = later._features(ds, x, returns, [r["role"] for r in plans])
        data = dict(ids=later._ids(ds, dates), dates=dates, x=x, events=events, pivot=pivot,
                    cutoff=cutoff, issued=issued, period=period, japan_open=japan_open,
                    japan_sessions=japan_sessions)
        info = dict(inputs=shared["sha256"], plan=later.PLANS[ds], requests=plans, sources=sources,
                    periods=periods, splits=splits, clock="America/New_York",
                    convention="Prior US-session ETF close at 16:00. Other series use local daily dates.")
        rec = _stamp(folder, ds, data, info, start)
        print(ds, N, events.shape, rec["sha256"], flush=True)


def outcomes(out: Path, ds: str, split="all"):
    """Reconstruct only the requested contiguous label slice, in saved ID order."""
    a, b = SPLITS[split]
    col = later.INDEX[ds][0]
    path = Path(out) / "inputs" / (ds + ".npz")
    common = path.with_name("finance.npz")
    rec = read(path.with_suffix(".json"))
    inputs = read(common.with_suffix(".json"))
    _require(rec["dataset"] == ds and rec["sha256"] == sha(path)
             and rec["inputs"] == sha(common) == inputs["sha256"]
             and rec["code"] == sha(Path(__file__)) == inputs["code"]
             and rec["helper"] == sha(Path(later.__file__))
             and rec["agent"] == sha(Path(paper_agent.__file__)), "Changed inputs or program")
    us, jp, calendar = _calendar(Path(out), offline=True)
    series, receipt = _series(Path(out), col, True, us, jp)
    _require(receipt == inputs["sources"][col] and calendar == inputs["calendar"],
             "Changed index or holiday archive")
    with np.load(common, allow_pickle=False) as f, np.load(path, allow_pickle=False) as z:
        dates = f["days"][a:b].astype(str)
        ends = f["window_end"][a:b].astype(str)
        windows = f["windows"][a:b]
        np.testing.assert_array_equal(dates, z["dates"][a:b])
        np.testing.assert_array_equal(z["ids"][a:b], later._ids(ds, dates))
        np.testing.assert_array_equal(z["x"][a:b], windows)
    _require(len(dates) == b - a, "Incomplete label slice")
    # Select only the required dates before computing changes or applying cutoffs.
    subset = series.loc[:dates[-1]]
    changes = later._session_changes(subset, ends, dates, windows[:, -1, col], col == 2)
    return later._labels(changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=ROOT.parent)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    stage(args.src, args.out, args.offline)
