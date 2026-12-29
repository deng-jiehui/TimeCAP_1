"""Blind extension of the two locked agent market plans to the later US-session year.

Run stage before fitting or scoring. Only outcomes reads an index archive and must
only be called from final evaluation after all predictions have been sealed.
"""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

import paper_agent
from ground_reader import metadata, publish, sha
from paper_tools_cache import RUNS, read

ARCHIVE = RUNS / "timecap_later_four_k32_w075_2024w40_seed2026"
INPUT_SHA = "c47469e5139d1eecd9e0642f1190da6b9bf18cf2b625f62edff2b96aae86bf15"
PLANS = {
    "finance_sp500": "c19f6056a4bd3031bda35d1ad22823b206b66bf0ead3d80d82f62628628433b7",
    "finance_nikkei": "a69edd2a56947a7bde97bd93c9e328af167be35797f92080920f44efb90aa625",
}
INDEX = {
    "finance_sp500": (0, "^GSPC", "America/New_York",
                      "7b8b176bd7a82cfb074517407618a40f31071305e1e71c57fa81624ff7913148"),
    "finance_nikkei": (2, "^N225", "Asia/Tokyo",
                       "83a221eabb8930958ef57c98f19183c879032502fd8728ebb3dcef0106568d55"),
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _inputs():
    path = ARCHIVE / "finance_inputs.npz"
    _require(sha(path) == INPUT_SHA, "Later input archive changed")
    with np.load(path, allow_pickle=False) as f:
        dates = f["days"].astype(str)
        ends = f["window_end"].astype(str)
        x = f["windows"]
        np.testing.assert_array_equal(f["ids"], _ids("finance", dates))
    _require(x.shape == (250, 20, 9) and np.isfinite(x).all() and (x > 0).all(),
             "Expected 250 complete 20 x 9 market windows")
    _require(dates[0] == "2024-10-01" and dates[-1] == "2025-09-30" and
             (ends < dates).all(), "Invalid target period or history ends")
    np.testing.assert_array_equal(ends[1:], dates[:-1])
    np.testing.assert_array_equal(x[1:, :-1], x[:-1, 1:])
    return dates, ends, x


def _ids(ds, dates):
    return np.array([ds + "_" + d.replace("-", "") for d in dates])


def _requests(src, ds):
    folder = src / "agent" / ds
    path = folder / "plan.json"
    _require(sha(path) == PLANS[ds], "Unexpected original agent plan")
    cfg = read(path)
    _require(cfg["dataset"] == ds and cfg["model"] == "deepseek-flash" and
             cfg["code"] == sha(Path(paper_agent.__file__)), "Agent or dataset mismatch")
    for i, expected in enumerate(cfg["messages_sha"]):
        _require(sha(folder / f"round{i}.json") == expected, "Agent transcript changed")
    for i in cfg["keep"]:
        call = cfg["calls"][i]
        _require(call["ok"] and call["id"] == i and call["request"]["tool"] == "market",
                 "Uncommitted ETF request")
        yield call["request"]


def _returns(frame, ends):
    # All ETFs trade on the same US sessions as the forecast origins. For the
    # first window use the immediately preceding session in the padded fetch.
    days = frame.date.to_numpy(str)
    _require((days[1:] > days[:-1]).all(), "Non-unique or non-ordered ETF calendar")
    pos = np.searchsorted(days, ends)
    _require(pos[0] > 0 and pos[-1] < len(days) and (np.diff(pos) == 1).all()
             and np.array_equal(days[pos], ends), "Missing or misaligned ETF session")
    picks = np.r_[pos[0] - 1, pos]
    selected = frame.iloc[picks]
    stamps = selected.issued.to_numpy(str)
    close = selected.close.to_numpy(float)
    _require(selected.valid.all() and (close > 0).all() and np.isfinite(close).all(),
             "Invalid ETF close")
    np.testing.assert_array_equal(stamps, np.char.add(days[picks], "T16:00"))
    return 100 * (close[1:] / close[:-1] - 1), stamps[1:]


def _features(ds, x, returns, roles):
    # Same column order and percentage-point arithmetic as paper_evidence.finance.
    col = INDEX[ds][0]
    local = 100 * (x[:, -1, col] / x[:, -2, col] - 1)
    raw = np.stack(returns, axis=1)
    pivot = np.zeros(len(x))
    if col == 2:
        currency = returns[roles.index("currency")]
        moves = [r if role == "hedged" else 100 * ((100 + r) / (100 + currency) - 1)
                 for role, r in zip(roles, returns, strict=True) if role in ("hedged", "unhedged")]
        pivot = np.mean(moves, axis=0) - local
    events = np.c_[pivot, raw, raw - local[:, None]]
    _require(np.isfinite(events).all(), "Non-finite external feature")
    return events, pivot


def stage(src: Path, out: Path, offline=False):
    """Use public ETF closes through the input end only. No target archives."""
    dates, ends, x = _inputs()
    cutoff = np.char.add(ends, "T16:00")
    folder = out / "later"
    folder.mkdir(parents=True, exist_ok=True)
    for ds in PLANS:
        start = monotonic()
        requests = list(_requests(src, ds))
        returns, issued, hashes = [], [], []
        for request in requests:
            frame, receipt = paper_agent.execute(out, ds, request, ends, offline)
            _require(receipt["ticker"] == request["code"] and receipt["currency"] == "USD"
                     and receipt["clock"] == "America/New_York" and receipt["instrument"] == "ETF",
                     "Wrong ETF identity, currency or exchange clock")
            value, stamp = _returns(frame, ends)
            returns.append(value)
            issued.append(stamp)
            hashes.append(receipt["sources"][0])
        events, pivot = _features(ds, x, returns, [r["role"] for r in requests])
        data = dict(ids=_ids(ds, dates), dates=dates, x=x, events=events, pivot=pivot,
                    cutoff=cutoff, issued=np.stack(issued, axis=1))
        _require((data["issued"] <= cutoff[:, None]).all() and (cutoff < dates).all(),
                 "ETF observation unavailable at forecast origin")
        path = folder / (ds + ".npz")
        record = path.with_suffix(".json")
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                _require(set(z.files) == set(data), "Unexpected staged columns")
                for key, value in data.items():
                    np.testing.assert_array_equal(z[key], value)
        else:
            publish(path, lambda f: np.savez_compressed(f, **data))
        info = dict(dataset=ds, sha256=sha(path), inputs=INPUT_SHA, plan=PLANS[ds],
                    code=sha(Path(__file__)), requests=requests, sources=hashes, rows=len(dates),
                    clock="America/New_York", dates=[dates[0], dates[-1]],
                    convention="US session, unadjusted ETF close available at 16:00 local time")
        if record.exists():
            old = read(record)
            _require(all(old[k] == v for k, v in info.items()), "Staged receipt mismatch")
        else:
            metadata(record, dict(info, seconds=monotonic() - start))
        print(ds, len(dates), [r["code"] for r in requests], events.shape, flush=True)


def _index_series(ds):
    # Local archive only. The original raw file is checked against both the
    # download receipt and the SHA pinned before evaluation.
    col, ticker, zone, expected = INDEX[ds]
    path = ARCHIVE / "sources" / f"market_{col}.json"
    rec = read(path.with_suffix(".json.source.json"))
    _require(sha(path) == rec["sha"] == expected, "Historical index archive changed")
    obj = read(path)["chart"]["result"][0]
    meta = obj["meta"]
    _require(meta["symbol"] == ticker and meta["exchangeTimezoneName"] == zone,
             "Incorrect archived index or exchange clock")
    days = pd.to_datetime(obj["timestamp"], unit="s", utc=True).tz_convert(zone)
    series = pd.Series(obj["indicators"]["quote"][0]["close"],
                       index=days.tz_localize(None).normalize()).dropna()
    _require(series.index.is_unique and series.index.is_monotonic_increasing and
             np.isfinite(series).all() and series.gt(0).all(), "Invalid index calendar")
    return series


def _session_changes(series, ends, dates, previous, carry):
    ix = pd.DatetimeIndex(np.r_[ends[:1], dates])
    # Forward fill before selecting US sessions, including Japanese sessions
    # that fall on US holidays. Never backfill using the next Tokyo close.
    values = series.reindex(ix, method="ffill" if carry else None).to_numpy(float)
    _require(np.isfinite(values).all(), "Missing index close")
    np.testing.assert_array_equal(values[:-1], previous)
    return values[1:] / values[:-1] - 1


def _labels(changes):
    return 1 + (changes > .01).astype(int) - (changes < -.01).astype(int)


def outcomes(out: Path, ds: str):
    """Evaluation only. Reconstruct strict +/-1% labels in staged sample order."""
    col = INDEX[ds][0]
    path = out / "later" / (ds + ".npz")
    rec = read(path.with_suffix(".json"))
    _require(sha(path) == rec["sha256"] and rec["dataset"] == ds and
             rec["code"] == sha(Path(__file__)), "Staged file not sealed by this module")
    dates, ends, x = _inputs()
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], _ids(ds, dates))
        np.testing.assert_array_equal(z["dates"], dates)
        np.testing.assert_array_equal(z["x"], x)
    changes = _session_changes(_index_series(ds), ends, dates, x[:, -1, col], col == 2)
    return _labels(changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    stage(args.src, args.out, args.offline)
