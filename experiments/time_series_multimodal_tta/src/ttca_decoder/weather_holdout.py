"""Five additional city-description tasks, with local archived TAFs and a sealed test reader.

These city labels differ from the airport observations used in earlier station studies.
All hours follow the source calendar. Forecasts use the same UTC convention as case_taf.
"""
import gzip
import io
from bisect import bisect_right
from datetime import timedelta
from functools import lru_cache
from itertools import islice
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

import case_taf as taf
import ground_data as gd
from paper_evidence import history


AIRPORTS = dict(Atlanta="KATL", Chicago="KORD", Denver="KDEN", Miami="KMIA", Seattle="KSEA")
CITIES = tuple(AIRPORTS)
ORIGINAL = dict(hs="Houston", ny="New York", sf="San Francisco")
FIELDS = ("humidity", "pressure", "temperature", "wind_speed", "wind_direction")
ZIP = gd.AREA / "cache/weather_source_audit/historical_hourly_weather.zip"
ZIP_SHA = "db40ffce67318f366115b82a6f693d6dc82c808f23514e2ddae56c0434f606d7"
ARCHIVE = taf.RUNS / "ttca_event_agent_v1_c01_b30_s2022-26/archive"
ORIGIN = pd.Timestamp("2012-10-01 12:00")
DAYS = pd.date_range("2016-01-01", "2017-10-27")
N = len(DAYS)
A, B = 3*N//5, 4*N//5
EVENTS = ("early_rain", "early_fraction", "early_moderate_or_heavy",
          "latest_rain", "latest_fraction", "latest_moderate_or_heavy",
          "latest_thunder", "latest_vicinity")


def sources(city):
    station = AIRPORTS[city]
    path = ARCHIVE / f"{station}_taf_2015-12-30_2018-01-01.csv"
    receipt = gd.read(path.with_suffix(".json"))
    assert f"station={station}&" in receipt["url"]
    assert gd.sha(path) == receipt["sha256"] and gd.sha(ZIP) == ZIP_SHA
    return {path: receipt["sha256"], ZIP: ZIP_SHA}


def _hours(file, cities, start, stop):
    """Read the half-open hourly interval only, even for the description file."""
    offset = (start-ORIGIN)//pd.Timedelta(hours=1)
    n = (stop-start)//pd.Timedelta(hours=1)
    assert offset >= 0 and n > 0
    with ZipFile(ZIP) as z, z.open(file+".csv") as f:
        header = next(f)
        data = header + b"".join(islice(f, offset, offset+n))
    frame = pd.read_csv(io.BytesIO(data), usecols=["datetime", *cities],
                        parse_dates=["datetime"]).set_index("datetime")
    assert frame.index.equals(pd.date_range(start, periods=n, freq="h"))
    return frame


@lru_cache(maxsize=2)
def _windows(cities, start, end):
    """Forward-fill on the source calendar, then form previous-day windows."""
    assert gd.sha(ZIP) == ZIP_SHA
    lo = start - timedelta(days=1)
    fields = [_hours(k, cities, ORIGIN, end).ffill().loc[lo:, list(cities)].to_numpy()
              for k in FIELDS]
    x = np.stack(fields, axis=-1).astype(np.float32).astype(float)
    assert np.isfinite(x).all() and x.shape == (24*((end-start).days+1), len(cities), 5)
    return x.transpose(1, 0, 2).reshape(len(cities), -1, 24, 5)


def _counts(city, start, end):
    frame = _hours("weather_description", [city], start, end + timedelta(days=1))
    s = frame[city].str.strip().str.lower()
    if not s.notna().all():
        raise ValueError(f"Missing city weather descriptions for {city}")
    return (s.str.contains("rain", regex=False) & s.ne("light rain")).to_numpy().reshape(-1, 24).sum(1)


def _bulletins(city):
    path = next(iter(sources(city)))
    # The earlier archive stores uncompressed CSVs. Use the existing parser unchanged.
    packed = io.BytesIO(gzip.compress(path.read_bytes(), compresslevel=1, mtime=0))
    index, sections, _, _ = taf.products([packed], AIRPORTS[city])
    times, keys = zip(*index)
    events = np.zeros((N, len(EVENTS)))
    issued = np.full((N, 2), "", dtype="U16")
    for i, t in enumerate(DAYS.to_pydatetime()):
        for j, hours in enumerate((6, 0)):
            deadline = t - timedelta(hours=hours)
            k = bisect_right(times, deadline-taf.MARGIN) - 1
            if k < 0 or times[k] <= t-taf.DAY:
                continue
            assert times[k]+taf.MARGIN <= deadline
            q = taf.quarter(sections[keys[k]], t)
            if not q[:, -1].any():
                continue
            issued[i, j] = taf.iso(times[k])
            events[i, 3*j:3*j+3] = q[:, 0].max(), q[:, 0].mean(), q[:, 1].max()
            if j == 1:
                events[i, 6:] = q[:, [3, 4]].max(axis=0)
    return events, issued


def dataset(city):
    """Return chronological, unshuffled inputs. No held-out descriptions are consumed."""
    if city not in AIRPORTS:
        raise KeyError(city)
    ds = "weather_" + city
    events, issued = _bulletins(city)
    x = _windows(CITIES, DAYS[0], DAYS[-1])[CITIES.index(city)].copy()
    dates = DAYS.strftime("%Y-%m-%d").to_numpy(str)
    counts = _counts(city, DAYS[0], DAYS[B-1])
    y = (counts > 0).astype(int)
    assert len(y) == B
    d = SimpleNamespace(ds=ds, group="weather", k=2, x=x, dates=dates,
                        ids=np.array([f"{ds}_{date}" for date in dates]),
                        tr=np.arange(A), val=np.arange(A, B), test=np.arange(B, N),
                        q=np.arange(A, N), train_y=y[:A], val_y=y[A:], train_hours=counts[:A])
    d.compact, d.actual = history(d)
    s = SimpleNamespace(events=events, issued=issued, ok=issued!="", p=np.zeros(N), cut=dates.copy())
    assert np.all(issued[s.ok] < np.broadcast_to(dates[:, None], issued.shape)[s.ok])
    return d, s


def labels(city):
    """Final scoring only. Returns labels in exactly the order of d.test."""
    if city not in AIRPORTS:
        raise KeyError(city)
    assert gd.sha(ZIP) == ZIP_SHA
    return (_counts(city, DAYS[B], DAYS[-1]) > 0).astype(int)


def verify_original():
    """Verify the same extraction against the original three training prefixes."""
    root = taf.RUNS / "timecap_agent_original_k5_k32_s2022-26/encoder"
    for i, (key, city) in enumerate(ORIGINAL.items()):
        with np.load(root / f"weather_{key}.npz") as data:
            tr = data["tr"]
            dates = pd.to_datetime(data["dates"][tr])
            assert dates.equals(pd.date_range(dates[0], dates[-1]))
            windows = _windows(tuple(ORIGINAL.values()), dates[0], dates[-1])[i]
            np.testing.assert_array_equal(windows, data["x"][tr])
            np.testing.assert_array_equal(_counts(city, dates[0], dates[-1]) > 0, data["train_y"])
            print(city, len(tr), "training windows and labels matched")


if __name__ == "__main__":
    verify_original()
    for name in CITIES:
        task, forecast = dataset(name)
        print(name, len(task.tr), len(task.val), len(task.test), forecast.ok.sum(0).tolist())
