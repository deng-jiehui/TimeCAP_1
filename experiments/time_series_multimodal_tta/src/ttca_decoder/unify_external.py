"""Independent, rolling one-step measurements. No task labels or fitted transforms.

The two headerless LLMTIME files give no unit or time-zone metadata. Keep raw
units and local naive times. The title-case copies omit observations.
"""
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[4] / "external/llmtime/datasets/memorization"
ETT = Path(__file__).resolve().parents[2] / "cache/unify"
FILES = {
    "ETTh1": ("ETTh1.csv", "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"),
    "ETTh2": ("ETTh2.csv", "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b"),
    "turkey_power": ("turkey_power_2022_daily.csv",
                     "1d8e951e426b5bcbb41e92c872d542c1b68f784172c6f3e08ab68c1db54210fd"),
    "istanbul_traffic": ("istanbul_traffic_last_two_weeks_hourly.csv",
                         "fd04ada7b45335e12cdd52847e618e4be3e1467a15cb59238c5a6d82fe8426f9"),
}
names = tuple(FILES)
WIDTH = 20


def _calendar(key):
    filename, digest = FILES[key]
    hourly = key in ("ETTh1", "ETTh2")
    payload = ((ETT if hourly else ROOT) / filename).read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError("Unexpected measurement archive for " + key)
    rows = payload.splitlines()
    if hourly:
        header, rows = rows[0], rows[1:]
        assert header == b"date,HUFL,HULL,MUFL,MULL,LUFL,LULL,OT"
        assert len(rows) == 17420 and all(s.count(b",") == 7 for s in rows)
        assert all(s.rpartition(b",")[2].strip().lower() not in (b"", b"na", b"nan", b"null") for s in rows)
    stamps = [datetime.fromisoformat(s.partition(b",")[0].decode("ascii")) for s in rows]
    if hourly:
        # Both transformers have the same start and a common hourly row clock.
        assert stamps[0] == datetime(2016, 7, 1) and stamps[-1] == datetime(2018, 6, 26, 19)
        assert all(b - a == timedelta(hours=1) for a, b in zip(stamps, stamps[1:]))
        breaks = np.array([], dtype=int)
    elif key == "turkey_power":
        assert len(stamps) == 366 and stamps[0] == datetime(2021, 12, 31, 16)
        # The first twelve entries of each 2022 month were parsed day-first.
        # Require exact agreement on every timestamp before using file order.
        days = [stamps[0] + timedelta(days=i) for i in range(len(stamps))]
        changes = 0
        for stamp, day in zip(stamps, days):
            if stamp != day:
                assert day.day <= 12 and stamp == day.replace(day=day.month, month=day.day)
                changes += 1
        assert changes == 132
        stamps = days
        breaks = np.array([], dtype=int)
    else:
        assert len(stamps) == 336
        minutes = np.diff(np.array(stamps, dtype="datetime64[m]")).astype(int)
        assert np.all(minutes >= 30)
        breaks = np.flatnonzero(minutes > 90)
        np.testing.assert_array_equal(breaks, [24, 132, 190, 253])
        np.testing.assert_array_equal(minutes[breaks], [762, 519, 922, 585])
    # Reject a gap anywhere from the first lag through the query itself.
    candidates = np.arange(WIDTH, len(rows))
    segment = np.searchsorted(breaks, np.arange(len(rows)))
    ix = candidates[segment[candidates] == segment[candidates - WIDTH]]
    assert len(ix) == len(rows) - WIDTH * (1 + len(breaks))
    stamps = np.array([s.isoformat() for s in stamps])
    assert (stamps[1:] > stamps[:-1]).all() and ix[-1] == len(rows) - 1
    tr, val, test = np.split(np.arange(len(ix)), [3 * len(ix) // 5, 4 * len(ix) // 5])
    return rows, stamps, ix, tr, val, test


def _read(rows, positions):
    unique, inverse = np.unique(positions.ravel(), return_inverse=True)
    # The last field is OT for ETT, the sole measurement for LLMTIME.
    values = np.array([float(rows[i].rpartition(b",")[2]) for i in unique])
    assert np.isfinite(values).all()
    return values[inverse].reshape(positions.shape)


def windows(key):
    """Return row i's last 20 measurements, excluding row i.

    During replay a realized measurement can occur in a later query history.
    No target column or label vector is returned, and the last observation
    is never decoded here. Use clock for ground_score's day/integer calendar.
    """
    rows, stamps, ix, tr, val, test = _calendar(key)
    lag = ix[:, None] - np.arange(WIDTH, 0, -1)
    assert (lag[:, -1] < ix).all() and lag.min() == 0 and lag.max() < len(rows) - 1
    dates = stamps[ix]
    clock = dates.astype("datetime64[D]").astype(str) if key == "turkey_power" else ix.copy()
    ids = np.char.add(key + "_", ix.astype(str))
    return SimpleNamespace(ids=ids, dates=dates, x=_read(rows, lag), tr=tr, val=val,
                           test=test, clock=clock, origin=stamps[ix - 1], positions=ix)


def final(key):
    """Only after the experiment lock, read the held-out next raw measurement."""
    rows, _, ix, _, _, test = _calendar(key)
    return _read(rows, ix[test])
