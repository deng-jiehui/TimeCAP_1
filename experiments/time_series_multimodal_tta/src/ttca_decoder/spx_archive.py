"""Unlabelled SPX/VIX windows for two historical cohorts through December 2011.

The main cohort uses only post-launch observations. The longer sensitivity
cohort includes Cboe's retrospective pre-launch series. Their test dates
overlap. The CLI stages inputs only. Pass split="test" to outcomes only
after freezing both cohorts' predictions.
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

import transport_later as later
from ground_reader import metadata, publish, sha
from paper_tools_cache import RUNS, get, read
from transport_later import _require

OUT = RUNS / "timecap_spx_archive_2003-11_s2022-26"
LONG_OUT = RUNS / "timecap_spx_archive_1990-11_s2022-26"
DS = "finance_sp500"
FIRST, LAUNCH, LAST = "1990-01-02", "2003-09-22", "2011-12-30"
VIX_URL = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
VIX_HASH = "a4e93f89df4039a424b35cd60e90b67af5273060db827a62ff1322a4c7c474c9"
METHODOLOGY = ("https://cdn.cboe.com/resources/indices/governance/"
               "Volatility_Index_Methodology_Cboe_Volatility_Index.pdf#page=8")
SPECIAL = ("1994-04-27", "2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14",
           "2004-06-11", "2007-01-02")
MISSING = ("1991-03-01", "1997-01-31", "1997-11-26", "1999-12-31")
N, LONG_N = 2066, 5527
A, B = 3 * N // 5, 4 * N // 5
LONG_A, LONG_B = 3 * LONG_N // 5, 4 * LONG_N // 5


def _splits(n):
    a, b = 3 * n // 5, 4 * n // 5
    return dict(train=(0, a), val=(a, b), trainval=(0, b), test=(b, n))


SPLITS = _splits(N)
LONG_SPLITS = _splits(LONG_N)


def _calendar(start):
    _require(start in {FIRST, LAUNCH}, "Unexpected history start")
    rules = [
        h.Holiday("New Year", month=1, day=1, observance=h.sunday_to_monday),
        h.Holiday("MLK", month=1, day=1, start_date="1998-01-01",
                  offset=h.DateOffset(weekday=h.MO(3))),
        h.USPresidentsDay, h.GoodFriday, h.USMemorialDay,
        h.Holiday("Independence", month=7, day=4, observance=h.nearest_workday),
        h.USLaborDay, h.USThanksgivingDay,
        h.Holiday("Christmas", month=12, day=25, observance=h.nearest_workday),
    ]
    holidays = h.AbstractHolidayCalendar(rules=rules).holidays(start, LAST)
    us = pd.bdate_range(start, LAST).difference(holidays.union(pd.to_datetime(list(SPECIAL))))
    _require(len(us) == 20 + (N if start == LAUNCH else LONG_N), "Calendar count changed")
    return us


def _spx(out, start, offline, stop=LAST):
    """Validate session timestamps and expose closes only through the requested date."""
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + quote("^GSPC", safe="")
    params = dict(period1=int(pd.Timestamp(start, tz="UTC").timestamp()),
                  period2=int(pd.Timestamp("2011-12-31", tz="UTC").timestamp()), interval="1d")
    path, rec = get(out / "raw/market", url, params, "json", offline)
    obj = read(path)["chart"]["result"][0]
    m = obj["meta"]
    _require(m["symbol"] == "^GSPC" and m["currency"] == "USD" and m["instrumentType"] == "INDEX"
             and m["exchangeTimezoneName"] == "America/New_York", "Unexpected SPX metadata")
    stamps = pd.to_datetime(obj["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
    days = stamps.tz_localize(None).normalize()
    pd.testing.assert_index_equal(days, _calendar(start))
    last = int(days.get_loc(pd.Timestamp(str(stop)))) + 1
    s = pd.Series(obj["indicators"]["quote"][0]["close"][:last], index=days[:last], name="SPX")
    _require(np.isfinite(s).all() and s.gt(0).all(), "Invalid SPX close")
    return s, dict(rec, symbol="^GSPC", clock="America/New_York", field="quote.close")


def _vix(out, us, offline):
    """Pin the Cboe daily CSV prefix. Keep only the historical portion through 2011."""
    path = out / "raw/vix_through_2011.csv"
    if not path.exists():
        source = LONG_OUT / "raw/vix_through_2011.csv"
        if source.exists():
            data = source.read_bytes()
        elif offline:
            raise FileNotFoundError(path)
        else:
            response = requests.get(VIX_URL, timeout=45, allow_redirects=False)
            response.raise_for_status()
            lines = response.content.splitlines()
            ends = [i for i, row in enumerate(lines) if row.startswith(b"12/30/2011,")]
            _require(len(ends) == 1, "Unexpected Cboe CSV format")
            data = b"\n".join(lines[:ends[0]+1]) + b"\n"
        _require(hashlib.sha256(data).hexdigest() == VIX_HASH, "Cboe archive changed")
        publish(path, lambda f: f.write(data))
    _require(sha(path) == VIX_HASH, "Changed VIX archive")
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df.DATE, format="%m/%d/%Y")
    s = df.CLOSE.loc[us[0]:us[-1]]
    _require(s.index.is_unique and s.index.is_monotonic_increasing and
             s.gt(0).all() and np.isfinite(s).all(), "Invalid Cboe VIX close")
    missing = us.difference(s.index).strftime("%Y-%m-%d").tolist()
    extra = s.index.difference(us).strftime("%Y-%m-%d").tolist()
    _require(missing == ([] if us[0] == pd.Timestamp(LAUNCH) else list(MISSING))
             and extra == ["2004-06-11"], "VIX coverage changed")
    aligned = s.reindex(us)
    observed = aligned.notna().to_numpy()
    # Never use the next quote. All four missing bars are pre-launch.
    aligned = aligned.ffill(limit=1)
    _require(aligned.notna().all(), "Unresolved VIX gap")
    rec = dict(url=VIX_URL, sha256=sha(path), field="CLOSE", launch=LAUNCH, method=METHODOLOGY,
               retrospective=bool(us[0] < pd.Timestamp(LAUNCH)), prior_close_used=missing,
               excluded_non_sessions=extra)
    return aligned, observed, rec


def stage(out, start, offline=False):
    t0 = monotonic()
    out = Path(out)
    folder = out / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    us = _calendar(start)
    # No last-day outcome is needed to stage all windows.
    spx, source = _spx(out, start, offline, us[-2])
    vix, observed, vix_source = _vix(out, us, offline)
    history = np.column_stack((spx.to_numpy(), vix.to_numpy()[:-1]))
    pos = np.arange(20, len(us))[:, None] + np.arange(-20, 0)
    x, vix_seen = history[pos], observed[pos]
    days = us.strftime("%Y-%m-%d").to_numpy(str)
    dates, ends = days[20:], days[19:-1]
    cutoff = np.char.add(ends, "T17:00")
    _require(x.shape == (len(dates), 20, 2) and np.isfinite(x).all() and (cutoff < dates).all()
             and (start == FIRST or vix_seen.all()), "Misaligned market history")
    np.testing.assert_array_equal(x[1:, :-1], x[:-1, 1:])
    np.testing.assert_array_equal(ends[1:], dates[:-1])
    split = {k: dict(begin=a, stop=b, first=dates[a], last=dates[b-1])
             for k, (a, b) in _splits(len(dates)).items()}
    data = dict(ids=later._ids(DS, dates), dates=dates, x=x, period=us[20:].strftime("%Y").to_numpy(str),
                cutoff=cutoff, vix_observed=vix_seen, window_end=ends)
    path = folder / (DS + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            _require(set(z.files) == set(data), "Unexpected input columns")
            for k, v in data.items():
                np.testing.assert_array_equal(v, z[k])
    else:
        publish(path, lambda f: np.savez_compressed(f, **data))
    info = dict(dataset=DS, rows=len(dates), columns=["^GSPC", "VIX"], target="^GSPC",
                sha256=sha(path), sources=[source, vix_source], code=sha(Path(__file__)),
                helper=sha(Path(later.__file__)), history_start=start, window=20,
                clock="America/New_York", convention="Previous US trading day, after close at 17:00 ET",
                splits=split, special_closures=[d for d in SPECIAL if d >= start],
                special_source="https://datashop.cboe.com/faqs")
    record = path.with_suffix(".json")
    if record.exists():
        old = read(record)
        _require(all(old[k] == v for k, v in info.items()), "Changed input receipt")
    else:
        metadata(record, dict(info, seconds=monotonic() - t0))
    print(start, x.shape, split, info["sha256"], flush=True)


def outcomes(out, ds, split):
    """The split is mandatory. Construct labels only within its own target interval."""
    _require(ds == DS, "Unexpected task")
    out = Path(out)
    path = out / "inputs" / (DS + ".npz")
    rec = read(path.with_suffix(".json"))
    start = rec["history_start"]
    us = _calendar(start)
    a, b = _splits(len(us)-20)[split]
    _require(rec["dataset"] == DS and rec["sha256"] == sha(path)
             and rec["code"] == sha(Path(__file__)) and rec["helper"] == sha(Path(later.__file__))
             and rec["sources"][1]["sha256"] == sha(out / "raw/vix_through_2011.csv") == VIX_HASH,
             "Changed inputs or code")
    days = us.strftime("%Y-%m-%d").to_numpy(str)
    dates, ends = days[20+a:20+b], days[19+a:19+b]
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"][a:b], later._ids(DS, dates))
        np.testing.assert_array_equal(z["dates"][a:b], dates)
        np.testing.assert_array_equal(z["window_end"][a:b], ends)
        previous = z["x"][a:b, -1, 0]
    series, receipt = _spx(out, start, True, dates[-1])
    _require(receipt == rec["sources"][0], "Changed SPX quote archive")
    changes = later._session_changes(series, ends, dates, previous, False)
    return later._labels(changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--long-out", type=Path, default=LONG_OUT)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    stage(args.out, LAUNCH, args.offline)
    stage(args.long_out, FIRST, args.offline)
