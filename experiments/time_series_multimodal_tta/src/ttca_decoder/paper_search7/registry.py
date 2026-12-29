"""One publication registry shared by every question. No labels are read by the registry."""

from dataclasses import dataclass, replace
from functools import lru_cache
import numpy as np
import pandas as pd
from common import read, sha, QUESTIONS
from cohort import DEFAULT, TASKS, contract

DAY = 86400
# Source metadata only. The predictor never receives a forecast-specific allow-list.
CITY = ("New York City", "San Francisco", "Houston", "", "", "", "")
FRESH = 7 * DAY  # longest publication cycle of the available measurements
CALENDAR = {spec["file"]: spec["calendar"] for spec in QUESTIONS}


@dataclass
class Feed:
    name: str
    dates: np.ndarray
    ts: np.ndarray
    values: np.ndarray


def release_clock(calendar, days, lag):
    day = pd.DatetimeIndex(days)
    if calendar == "C1":
        # The source adapter selected an offset from strictly earlier temperature data.
        assert set(lag) <= {0, 1}
        return day.asi8 // 10**9 - lag.astype(int) * DAY
    if calendar == "C2":
        # Corresponds to the frozen historical exchange contract in asof7/tape.py.
        prior = day[:-1]
        m, d = prior.month, prior.day
        half = (
            ((m == 11) & (prior.weekday == 4) & (d >= 23) & (d <= 29))
            | ((m == 7) & (d == 3))
            | ((m == 12) & (d == 24))
        )
        last = prior + pd.to_timedelta(np.where(half, 13, 16), unit="h")
        return np.r_[0, last.tz_localize("America/New_York").asi8 // 10**9]
    assert calendar == "C3"
    return day.asi8 // 10**9


def path(t, main):
    return DEFAULT / ("sources" if main else "development") / (t + ".npz")


def meta(t, main):
    f = path(t, main)
    r = read(f.with_suffix(".json"))
    assert r["sha256"] == sha(f) and r["endpoint_labels"] is False
    return r


@lru_cache(maxsize=2)
def library(main):
    pool = {}
    clocks = {}
    dates = {}
    for t, place in zip(TASKS, CITY):
        r = meta(t, main)
        with np.load(path(t, main), allow_pickle=False) as f:
            days = f["dates"]
            declared = days.astype("datetime64[D]").astype(np.int64) * DAY
            ts = release_clock(CALENDAR[t], days, f["age"])
            assert len(ts) == r["n"] and np.all(np.diff(ts) >= 0) and np.all(ts <= declared)
            clocks[t], dates[t] = ts, declared
            for j, value in enumerate(f["names"]):
                name = (place + " " + value).strip()
                v = f[f"tool{j}"].astype(float)
                assert len(v) == len(ts) and not np.isinf(v).any()
                pool.setdefault(name, []).append((declared, ts, v))
    result = []
    for name, records in pool.items():
        d, u, v = [np.concatenate(x) for x in zip(*records)]
        order = np.argsort(d, kind="stable")
        d, u, v = d[order], u[order], v[order]
        same = np.flatnonzero(np.diff(d) == 0)
        if len(same):
            np.testing.assert_array_equal(u[same], u[same + 1])
            np.testing.assert_array_equal(v[same], v[same + 1])
        keep = np.r_[True, np.diff(d) != 0] & (u > 0)
        assert np.all(np.diff(u[keep]) >= 0)
        result.append(Feed(name, d[keep], u[keep], v[keep]))
    assert len(result) == 27
    return tuple(result), clocks, dates


def align(feed, ts, dates):
    # Require both the archived row key and its source availability bound.
    j = (
        np.minimum(
            np.searchsorted(feed.ts, ts, side="right"), np.searchsorted(feed.dates, dates, side="right")
        )
        - 1
    )
    good = j >= 0
    good &= (ts - feed.ts[j]) <= FRESH
    assert np.all(feed.ts[j[good]] <= ts[good])
    assert np.all(feed.dates[j[good]] <= dates[good])
    values = feed.values[j].copy()
    values[~good] = np.nan
    u = np.where(good, feed.ts[j], -1)
    return values, u


def prepare(t, stage, root):
    main = stage == "paper"
    d, ref = contract(t, stage, root)
    registry, clocks, dates = library(main)
    ts = clocks[t][: d.n]
    day = dates[t][: d.n]
    assert np.array_equal(day[ref.query], ref.dates.astype("datetime64[D]").astype(np.int64) * DAY)
    selected = []
    fields = []
    times = []
    for stream in registry:
        a, u = align(stream, ts, day)
        # A model cannot learn a response to a completely absent channel.
        # Eligibility is a property of the support, never of today's value.
        if np.isfinite(a[: d.m]).any():
            selected.append(stream.name)
            fields.append(a)
            times.append(u)
    assert len(selected) > 1 and len(selected) == len(set(selected))
    assert np.all(ts[ref.query] > 0)
    ref.observed = np.stack(times, axis=1)
    ref.conservative = d.cutoff.copy()
    ref.catalogue = tuple(v.name for v in registry)
    return replace(d, cutoff=ts, names=tuple(selected), tools=tuple(fields)), ref
