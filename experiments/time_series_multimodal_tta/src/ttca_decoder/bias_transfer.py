"""Stage a TOPIX ETF transfer task, 2012-01-03 to 2026-09-30.

finance_nikkei is a compatibility key for the original EWJ/DXJ/FXY plan.
Both the third history column and prediction target are 1308.T. The CLI
produces no labels. Call outcomes(..., "test") only for frozen predictions.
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
from pypdf import PdfReader

import bias_archive as archive
import paper_agent
import transport_forward as forward
import transport_later as later
from ground_reader import metadata, publish, sha
from paper_tools_cache import ROOT, RUNS, get, read
from transport_later import _require

OUT = RUNS / "timecap_bias_transfer_1308_k32_s2022-26"
DS, TARGET = "finance_nikkei", "1308.T"
FIRST, LAST = "2011-11-01", "2026-09-30"
YEAR_COUNTS = (250, 252, 252, 252, 252, 251, 251, 252, 253, 252, 251, 250, 252, 250, 187)
N = sum(YEAR_COUNTS)
A, B = 3 * N // 5, 4 * N // 5
SPLITS = dict(train=(0, A), val=(A, B), trainval=(0, B), test=(B, N), all=(0, N))
MARKETS = (*forward.MARKETS[:2], TARGET, *forward.MARKETS[3:])
SPANS = ((FIRST, "2018-12-31"), ("2018-12-28", "2023-11-01"), ("2023-11-01", LAST))
ETF_SPANS = ((FIRST, "2018-12-28"), SPANS[1], ("2023-11-01", "2026-09-29"))
JP_HALT = "https://www.jpx.co.jp/english/news/1030/20201001-05.html"
QUOTE_URL = ("https://www.jpx.co.jp/english/markets/statistics-equities/daily/"
             "sjcobq0000029kfq-att/stq_20251024.pdf")
QUOTE_HASH = "fa1bd91f82f10772eaa6cc2b563f53f0fe4d32fa1ccb748def7dafe25b2667ec"


def _reuse(out):
    """Copy verified matching Yahoo requests. Only write inside this run."""
    dest = out / "raw/market"
    dest.mkdir(parents=True, exist_ok=True)
    for origin in (archive.OUT, forward.OUT):
        for ds in ("finance", DS):
            record = origin / "inputs" / (ds + ".json")
            if not record.exists():
                continue
            for i, item in enumerate(read(record)["sources"]):
                if ds == "finance" and i == 2:
                    continue
                path = origin / "raw/market" / item["file"]
                if not path.exists():
                    continue
                _require(sha(path) == item["sha256"], "Changed source archive")
                for source in (path, path.with_suffix(".meta.json")):
                    if not (dest / source.name).exists():
                        publish(dest / source.name, lambda f: f.write(source.read_bytes()))


def _public(path, url, offline):
    if not path.exists():
        if offline:
            raise FileNotFoundError(path)
        r = requests.get(url, timeout=60, allow_redirects=False)
        r.raise_for_status()
        publish(path, lambda f: f.write(r.content))


def _calendar(out, offline):
    days = pd.bdate_range(FIRST, LAST)
    rules = [
        h.Holiday("New Year", month=1, day=1, observance=h.sunday_to_monday),
        h.USMartinLutherKingJr, h.USPresidentsDay, h.GoodFriday, h.USMemorialDay,
        h.Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=h.nearest_workday),
        h.Holiday("Independence", month=7, day=4, observance=h.nearest_workday),
        h.USLaborDay, h.USThanksgivingDay,
        h.Holiday("Christmas", month=12, day=25, observance=h.nearest_workday),
    ]
    regular = h.AbstractHolidayCalendar(rules=rules).holidays(FIRST, LAST)
    special = pd.to_datetime(["2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09"])
    us = days.difference(regular.union(special))
    _require(tuple((us.year == y).sum() for y in range(2011, 2027)) == (42, *YEAR_COUNTS),
             "US session count changed")
    path = out / "raw/japan.csv"
    cached = archive.OUT / "raw/japan.csv"
    if not path.exists() and cached.exists():
        publish(path, lambda f: f.write(cached.read_bytes()))
    _public(path, archive.JP_URL, offline)
    table = pd.read_csv(path, encoding="cp932")
    holidays = pd.to_datetime(table.iloc[:, 0], format="%Y/%m/%d")
    local = holidays[(holidays >= FIRST) & (holidays <= LAST)].sort_values()
    key = hashlib.sha256("\n".join(local.dt.strftime("%Y-%m-%d")).encode()).hexdigest()
    _require(key == "f9f8bdfee64eb11b096c6f07eed1371448397ed2851941b55401d0be1709f086",
             "Japanese holiday table changed")
    shutdown = pd.to_datetime(["2020-10-01"])
    closed = days.strftime("%m-%d").isin(["01-02", "01-03", "12-31"])
    jp = days[~closed].difference(holidays).difference(shutdown)
    info = dict(jp_source=archive.JP_URL, jp_file_sha256=sha(path), jp_date_sha256=key,
                jp_rules=archive.JP_CALENDAR, jp_halt=JP_HALT, us_special=archive.US_SPECIAL,
                us_extra_closures=special.strftime("%Y-%m-%d").tolist())
    return us, jp, info


def _jpx_close(out, offline):
    """One missing open-day bar. Extract the closing auction from that day's JPX sheet."""
    path = out / "raw/stq_20251024.pdf"
    _public(path, QUOTE_URL, offline)
    _require(sha(path) == QUOTE_HASH, "Changed JPX daily data")
    page = PdfReader(path).pages[167].extract_text(extraction_mode="layout")
    _require("2025年10月24日" in page and "ListedIndexFundTOPIX" in "".join(page.split()),
             "Unexpected JPX sheet")
    rows = [line.split() for line in page.splitlines() if line.strip().startswith("1308 ")]
    _require(len(rows) == 1 and rows[0][:3] == ["1308", "1", "上場ＴＰＸ"], "Missing JPX 1308")
    # Columns after code/unit/name: morning OHLC, afternoon OHLC.
    o, high, low, close = [float(v.replace(",", "")) for v in rows[0][7:11]]
    _require(0 < low <= min(o, close) <= max(o, close) <= high, "Invalid JPX quotation")
    return close, dict(url=QUOTE_URL, sha256=QUOTE_HASH, page=168, column="afternoon close", code="1308")


def _one(out, col, start, stop, offline):
    ticker, zone = MARKETS[col], forward.ZONES[col]
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + quote(ticker, safe="")

    def epoch(day, shift):
        return int((pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=shift)).timestamp())

    params = dict(period1=epoch(start, -1), period2=epoch(stop, 2), interval="1d")
    path, receipt = get(out / "raw/market", url, params, "json", offline)
    obj = read(path)["chart"]["result"][0]
    meta = obj["meta"]
    kind = "ETF" if col == 2 else forward.TYPES[col]
    allowed = {ticker, "USDJPY=X"} if ticker == "JPY=X" else {ticker}
    _require(meta["symbol"] in allowed and meta["exchangeTimezoneName"] == zone
             and meta["instrumentType"] == kind and (col != 2 or meta["currency"] == "JPY"),
             f"Unexpected market series for {ticker}")
    times = pd.to_datetime(obj["timestamp"], unit="s", utc=True).tz_convert(zone)
    # Never use adjclose or a retrospectively dividend-adjusted field.
    s = pd.Series(obj["indicators"]["quote"][0]["close"],
                  index=times.tz_localize(None).normalize(), name=ticker).dropna().loc[start:stop]
    _require(s.index.is_monotonic_increasing and s.index.is_unique and np.isfinite(s).all(),
             f"Invalid market series for {ticker}")
    # The April 2020 WTI settlement was negative. Keep the original value.
    nonpositive = s.index[s <= 0].strftime("%Y-%m-%d").tolist()
    _require(not nonpositive or (ticker == "CL=F" and nonpositive == ["2020-04-20"]),
             f"Invalid quote in {ticker}")
    return s, dict(receipt, symbol=meta["symbol"], clock=zone, field="quote.close", rows=len(s))


def _target(out, jp, offline):
    s, receipt = _one(out, 2, FIRST, LAST, offline)
    removed = s.index.difference(jp).strftime("%Y-%m-%d").tolist()
    missing = jp.difference(s.index).strftime("%Y-%m-%d").tolist()
    _require(set(missing) <= {"2025-10-24"}, "Unexpected missing Tokyo session")
    patch = None
    if missing:
        close, patch = _jpx_close(out, offline)
        s.loc[pd.Timestamp(missing[0])] = close
    s = s.loc[jp]
    _require(s.gt(0).all() and s.notna().all(), "Missing TOPIX ETF quote")
    return s, dict(receipt, removed_non_sessions=removed, missing=missing, repair=patch)


def _join(parts):
    for prev, nxt in zip(parts, parts[1:]):
        common = prev.index.intersection(nxt.index)
        _require(len(common) > 0, "No overlap between downloads")
        np.testing.assert_array_equal(prev.loc[common].to_numpy(), nxt.loc[common].to_numpy())
    merged = pd.concat(parts)
    merged = merged[~merged.index.duplicated()]
    _require(merged.index.is_monotonic_increasing, "Unordered download segments")
    return merged


def _events(out, src, ends, days, x, offline):
    plans = list(later._requests(src, DS))
    returns, stamps, sources = [], [], []
    for request in plans:
        parts, records = [], []
        for first, last in ETF_SPANS:
            span = np.array([str(np.datetime64(first) + np.timedelta64(10, "D")), last])
            frame, rec = paper_agent.execute(out, DS, request, span, offline)
            _require(rec["ticker"] == request["code"] and rec["currency"] == "USD" and
                     rec["clock"] == "America/New_York" and rec["instrument"] == "ETF",
                     "Wrong ETF identity or clock")
            parts.append(frame.set_index("date"))
            records.append(rec["sources"][0])
        frame = _join(parts).reset_index()
        np.testing.assert_array_equal(frame.date.to_numpy(str), days[:-1])
        _require(frame.valid.all(), "Missing ETF close")
        value, stamp = later._returns(frame, ends)
        returns.append(value)
        stamps.append(stamp)
        sources.append(records)
    events, pivot = later._features(DS, x, returns, [r["role"] for r in plans])
    return events, pivot, np.stack(stamps, axis=1), plans, sources


def _stamp(folder, name, data, info, start):
    path = folder / (name + ".npz")
    record = path.with_suffix(".json")
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            _require(set(z.files) == set(data), "Unexpected staged columns")
            for k, v in data.items():
                np.testing.assert_array_equal(z[k], v)
    else:
        publish(path, lambda f: np.savez_compressed(f, **data))
    rec = dict(info, dataset=name, rows=N, sha256=sha(path), code=sha(Path(__file__)),
               helper=sha(Path(later.__file__)), agent=sha(Path(paper_agent.__file__)),
               target=TARGET, name="Listed Index Fund TOPIX", currency="JPY", field="quote.close")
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
    _reuse(out)
    us, jp, calendar = _calendar(out, offline)
    series, receipts = [], []
    for i in range(len(MARKETS)):
        if i == 2:
            s, records = _target(out, jp, offline)
        else:
            parts, records = zip(*[_one(out, i, a, b, offline) for a, b in SPANS])
            s, records = _join(parts), list(records)
        series.append(s)
        receipts.append(records)
    pd.testing.assert_index_equal(series[0].index, us)
    _require(us.difference(series[1].index).empty, "Missing VIX session")
    panel = pd.concat(series, axis=1).sort_index().ffill().loc[us]
    np.testing.assert_array_equal(panel.columns, MARKETS)
    ix = np.flatnonzero(us.year >= 2012)
    _require(len(ix) == N and ix[0] >= 30, "Invalid warmup or history")
    x = panel.to_numpy(dtype=float)[ix[:, None] + np.arange(-20, 0)]
    days = us.strftime("%Y-%m-%d").to_numpy(str)
    dates, ends = days[ix], days[ix - 1]
    period = us[ix].strftime("%Y").to_numpy(str)
    cutoff = np.char.add(ends, "T16:00")
    japan_open = us[ix].isin(jp)
    pos = jp.searchsorted(us, side="right")
    japan_sessions = pos[ix] - pos[ix - 1]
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
    events, pivot, issued, plans, sources = _events(out, src, ends, days, x, offline)
    _require((issued == cutoff[:, None]).all(), "Misaligned ETF quote")
    common = dict(ids=later._ids("finance", dates), days=dates.astype("datetime64[D]"),
                  windows=x, window_end=ends.astype("datetime64[D]"))
    info = dict(columns=list(MARKETS), sources=receipts, calendar=calendar, periods=periods,
                splits=splits, warmup=int(ix[0]), alignment="Local date, carry forward to US sessions")
    shared = _stamp(folder, "finance", common, info, start)
    data = dict(ids=later._ids(DS, dates), dates=dates, x=x, events=events, pivot=pivot,
                cutoff=cutoff, issued=issued, period=period, japan_open=japan_open,
                japan_sessions=japan_sessions)
    info = dict(inputs=shared["sha256"], plan=later.PLANS[DS], requests=plans, sources=sources,
                periods=periods, splits=splits, clock="America/New_York",
                convention="Prior US-session ETF close at 16:00. Other series use local daily dates.")
    rec = _stamp(folder, DS, data, info, start)
    print(TARGET, N, x.shape, events.shape, rec["sha256"], flush=True)


def outcomes(out: Path, ds: str, split="all"):
    """Only compute labels on the requested contiguous segment."""
    _require(ds == DS, "The transfer task only supports the finance_nikkei compatibility key")
    a, b = SPLITS[split]
    path = Path(out) / "inputs" / (ds + ".npz")
    common = path.with_name("finance.npz")
    rec, inputs = read(path.with_suffix(".json")), read(common.with_suffix(".json"))
    _require(rec["dataset"] == ds and rec["sha256"] == sha(path)
             and rec["inputs"] == sha(common) == inputs["sha256"]
             and rec["code"] == sha(Path(__file__)) == inputs["code"]
             and rec["target"] == inputs["target"] == TARGET
             and rec["helper"] == sha(Path(later.__file__))
             and rec["agent"] == sha(Path(paper_agent.__file__)), "Changed inputs or program")
    _, jp, calendar = _calendar(Path(out), True)
    series, receipt = _target(Path(out), jp, True)
    _require(receipt == inputs["sources"][2] and calendar == inputs["calendar"],
             "Changed market or holiday archive")
    with np.load(common, allow_pickle=False) as f, np.load(path, allow_pickle=False) as z:
        dates = f["days"][a:b].astype(str)
        ends = f["window_end"][a:b].astype(str)
        windows = f["windows"][a:b]
        np.testing.assert_array_equal(dates, z["dates"][a:b])
        np.testing.assert_array_equal(z["ids"][a:b], later._ids(ds, dates))
        np.testing.assert_array_equal(z["x"][a:b], windows)
    _require(len(dates) == b - a, "Incomplete label slice")
    changes = later._session_changes(series.loc[:dates[-1]], ends, dates, windows[:, -1, 2], True)
    return later._labels(changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=ROOT.parent)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    stage(args.src, args.out, args.offline)
