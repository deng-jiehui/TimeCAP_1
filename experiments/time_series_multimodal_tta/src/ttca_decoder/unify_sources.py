"""Univariate 20→1 source tasks from two frozen UCI archives.

Each frequency uses disjoint train/calibration bins. No interpolation, rolling
normalization, weather columns or observation from the back half of validation.
"""
from io import BytesIO
from itertools import islice
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

import ground_data as gd


CACHE = gd.AREA / "cache/unify"
POWER = "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff"
BIKE = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
FIELDS = ("Global_active_power", "Global_reactive_power", "Voltage")
COUNTS = ("cnt", "casual", "registered")
WIDTH = 21


def _prefix(archive, digest, member, n, **kw):
    """Limit the parser itself to n data lines, including no read-ahead rows."""
    path = CACHE / archive
    if gd.sha(path) != digest:
        raise ValueError(f"Changed archive {path}")
    with ZipFile(path) as z, z.open(member) as f, BytesIO() as prefix:
        prefix.writelines(islice(f, n + 1))
        prefix.seek(0)
        frame = pd.read_csv(prefix, **kw)
    assert len(frame) == n
    return frame


def _split(n):
    a, b = 3 * n // 5, 4 * n // 5
    return a, a + (b - a) // 2, b


def _windows(t, v, minutes):
    assert len(v) == len(t) >= WIDTH and (t[1:] > t[:-1]).all()
    dt = np.timedelta64(minutes, "m")
    assert np.all(np.diff(t) >= dt)
    view = np.lib.stride_tricks.sliding_window_view(v, WIDTH)
    continuous = t[WIDTH-1:] - t[:len(view)] == (WIDTH-1) * dt
    finite = np.isfinite(view).all(1)
    valid = finite & continuous
    targets = t[WIDTH-1:][valid]
    assert len(targets) and view.dtype == np.float64
    info = dict(bins=len(v), missing=int((~np.isfinite(v)).sum()),
                discontinuous=int((~continuous).sum()), invalid_complete_clock=int((~finite & continuous).sum()),
                windows=len(targets), first=str(t[0]), last=str(t[-1]),
                first_target=str(targets[0]), last_target=str(targets[-1]))
    return view[valid], info


def _tasks(out, name, t, values, a, minutes, fields, common):
    assert values.shape == (len(t), len(fields))
    assert t[a-1] + np.timedelta64(minutes, "m") <= t[a]
    for j, field in enumerate(fields):
        train, tr = _windows(t[:a], values[:a, j], minutes)
        cal, ca = _windows(t[a:], values[a:, j], minutes)
        info = dict(**common, field=field, minutes=minutes, history=WIDTH-1,
                    time="left endpoint of local observation bin", train=tr, cal=ca)
        key = f"{name}_{minutes}m_{field}"
        out[key] = SimpleNamespace(train=train, cal=cal, info=info)


def _power(out):
    # UCI Individual Household Electric Power Consumption. The pinned archive
    # spans 2,075,259 minutes. Split complete wall-clock hours on both grids.
    start = np.datetime64("2006-12-16T17:24", "m")
    begin = np.datetime64("2006-12-16T18:00", "m")
    end = np.datetime64("2010-11-26T21:00", "m")
    count = int((end - begin) / np.timedelta64(1, "h"))
    a, c, b = _split(count)
    offset = int((begin - start) / np.timedelta64(1, "m"))
    n = offset + 60 * c
    f = _prefix("power.zip", POWER, "household_power_consumption.txt", n,
                sep=";", na_values=["?"], usecols=["Date", "Time", *FIELDS])
    # Independently verify every minute in the prefix, including missing-value rows.
    days = pd.to_datetime(f.Date, format="%d/%m/%Y").to_numpy(dtype="datetime64[m]")
    clock = pd.to_timedelta(f.Time).to_numpy(dtype="timedelta64[s]")
    np.testing.assert_array_equal(days + clock, start + np.arange(n).astype("timedelta64[m]"))
    values = f.loc[:, list(FIELDS)].to_numpy(dtype=float)[offset:]
    edges = [str(begin + np.timedelta64(i, "h")) for i in (0, a, c, b, count)]
    common = dict(archive="power.zip", member="household_power_consumption.txt", sha256=POWER,
                  doi="10.24432/C58K54", split_unit="full clock hours", prefix_rows=n,
                  edges_train_cal_select_test_end=edges, split_hours=[a, b-a, count-b])
    for minutes in (15, 60):
        # Ordinary mean invalidates an entire bin even if just one minute is missing.
        bins = values.reshape(-1, minutes, len(FIELDS)).mean(1)
        t = begin + np.arange(len(bins)) * np.timedelta64(minutes, "m")
        _tasks(out, "power", t, bins, a * (60 // minutes), minutes, FIELDS, common)


def _bike(out):
    count = 17379  # Number of hour.csv rows in the archive's Readme.txt.
    a, c, b = _split(count)
    f = _prefix("bike.zip", BIKE, "hour.csv", c, usecols=["instant", "dteday", "hr", *COUNTS])
    np.testing.assert_array_equal(f.instant, np.arange(1, c+1))
    assert f.hr.between(0, 23).all()
    t = f.dteday.to_numpy(dtype="datetime64[m]") + f.hr.to_numpy(dtype="timedelta64[h]")
    values = f.loc[:, list(COUNTS)].to_numpy(dtype=float)
    np.testing.assert_array_equal(values[:, 0], values[:, 1:].sum(1))
    common = dict(archive="bike.zip", member="hour.csv", sha256=BIKE, doi="10.24432/C5W894",
                  citation="Fanaee-T & Gama, 2013, doi:10.1007/s13748-013-0040-3",
                  split_unit="chronological hourly records", prefix_rows=c,
                  edges_train_cal_select_test_end=[0, a, c, b, count], split_rows=[a, b-a, count-b])
    _tasks(out, "bike", t, values, a, 60, COUNTS, common)


def sources():
    """Nine trajectories. Each row is 20 prior bins and one next-bin value."""
    out = {}
    _power(out)
    _bike(out)
    return out
