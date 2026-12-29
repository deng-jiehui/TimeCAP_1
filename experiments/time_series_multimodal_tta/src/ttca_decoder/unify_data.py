"""As-of inputs for transfer, with separate entry points for source supervision.

The feature loader opens only named input members of the archives. Hash checks
operate on opaque bytes. No normalization, retrieval, votes or test outcomes.
Healthcare clocks are measurement weeks, not guarantees of publication time.
"""
import pickle
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

import bias_archive as ba
from bias_calendar import tokyo_sessions
import ground_data as gd
from paper_evidence import align
from paper_tools_cache import ROOT, RUNS


SRC = ROOT.parent
CLEAN = RUNS / "timecap_asof_clean_bert_d64_lr-1e4_bs-16_ep100_s2022-26"
ASOF = RUNS / "timecap_asof_df5_k32_c0.1_h64_s2022-26"
EARLY = ("early_finance_sp500", "early_finance_nikkei")


def _encoder(ds):
    if ds not in gd.DS:
        raise ValueError(ds)
    root = CLEAN if ds == gd.MORT else SRC
    key = "encoder/" + ds + ".npz"
    plan = gd.read(root / "protocol.json")
    if root == CLEAN:
        digest = plan["input_sha256"]
        assert digest == gd.read(root / "lock.json")["files"][key]
    else:
        digest = plan["tasks"][ds]["encoder"]
    assert gd.sha(root / key) == digest
    return root / key


def _measurements(d):
    """Verify every history member against its strictly earlier measurement date."""
    def raw(file):
        with (gd.ROOT / "dataset" / d.group / file).open("rb") as stream:
            return np.asarray(pickle.load(stream))

    name = d.ds.split("_", 1)[1]
    row = np.asarray([int(i.rsplit("_", 1)[1]) for i in d.ids])
    width = 24 if d.group == "weather" else 20
    if d.ds != gd.MORT:
        np.testing.assert_array_equal(row, np.arange(len(row)) * (24 if width == 24 else 1))
    if d.group == "weather":
        x = raw(f"time_series_{name}.pkl")
        days = raw("dates.pkl").astype("datetime64[D]")
    else:
        data = raw("time_series.pkl" if d.group == "finance" else f"time_series_{name}.pkl")
        x = data[:, 1:]
        if d.group == "finance":
            days = data[:, 0].astype("datetime64[D]")
        else:
            def sunday(s):
                season, week = s.split()
                return gd.calendar(int(season[:4]) + int("-" in season and int(week) < 40), int(week))
            days = np.array([sunday(s) for s in data[:, 0]], dtype="datetime64[D]")
    target = days[row + width]
    np.testing.assert_array_equal(d.dates, target.astype(str))
    if d.ds == gd.MORT:
        # The released row order puts January ahead of October in each season.
        order = days.argsort()
        history = order[np.searchsorted(days[order], target)[:, None] - np.arange(width, 0, -1)]
        assert (len(d.tr), len(d.val), len(d.test)) == (212, 54, 75)
        np.testing.assert_array_equal(np.sort(row[d.test]), np.arange(300, 375))
    else:
        history = row[:, None] + np.arange(width)
    lag = (target[:, None] - days[history]).astype(int)
    assert (lag > 0).all()
    if d.group == "weather":
        assert (lag == 1).all()
    elif d.group == "healthcare":
        assert (lag == 7 * np.arange(width, 0, -1)).all()
    else:
        assert (np.diff(lag, axis=1) < 0).all()
        np.testing.assert_array_equal(d.cut.astype("datetime64[D]"), days[history[:, -1]])
    np.testing.assert_array_equal(x[history].astype(np.float32), d.x)


def _main(ds):
    with np.load(_encoder(ds), allow_pickle=False) as z:
        d = SimpleNamespace(ds=ds, group=ds.split("_")[0], x=z["x"].astype(float),
                            **{k: z[k] for k in ("ids", "dates", "tr", "val", "test")})
    s = align(d, SRC / "agent")
    d.events, d.pivot, d.issued, d.cut, d.ok = s.events, s.p, s.issued, s.cut, s.ok
    _measurements(d)
    key = f"encoded/{ds}.npz"
    assert gd.sha(ASOF / key) == gd.read(ASOF / "lock.json")["files"][key]
    with np.load(ASOF / key, allow_pickle=False) as z:
        # Earlier financial assets include additional later days. Never use them here.
        for k in ("ids", "dates"):
            np.testing.assert_array_equal(z[k][:len(d.ids)], getattr(d, k))
        if d.group != "finance":
            np.testing.assert_array_equal(z["events"][:, :d.events.shape[1]], d.events)
    return d


def _archive(ds):
    name = ds.removeprefix("early_")
    path = ba.OUT / "inputs" / (name + ".npz")
    shared = path.with_name("finance.npz")
    rec = gd.read(path.with_suffix(".json"))
    assert rec["dataset"] == name and rec["sha256"] == gd.sha(path)
    assert rec["inputs"] == gd.sha(shared) == gd.read(shared.with_suffix(".json"))["sha256"]
    with np.load(path, allow_pickle=False) as f, np.load(shared, allow_pickle=False) as s:
        tr, val, test = np.split(np.arange(ba.N), [ba.A, ba.B])
        d = SimpleNamespace(ds=ds, group="finance", tr=tr, val=val, test=test, cut=f["cutoff"],
                            **{k: f[k] for k in ("ids", "dates", "x", "events", "pivot", "issued")})
        d.ok = d.issued != ""
        np.testing.assert_array_equal(d.dates, s["days"].astype(str))
        np.testing.assert_array_equal(d.ids, ba.later._ids(name, d.dates))
        np.testing.assert_array_equal(d.cut.astype("datetime64[D]"), s["window_end"])
        np.testing.assert_array_equal(d.x, s["windows"])
        np.testing.assert_array_equal(d.x[1:, :-1], d.x[:-1, 1:])
        np.testing.assert_array_equal(f["japan_sessions"], tokyo_sessions(d.cut, d.dates))
    assert d.dates[d.tr[-1]] == "2016-03-15"
    return d


def inputs(ds):
    """Return input windows, dates, split indices and dated sources, without labels."""
    d = _archive(ds) if ds in EARLY else _main(ds)
    n = len(d.ids)
    np.testing.assert_array_equal(np.r_[d.tr, d.val, d.test], np.arange(n))
    assert n == len(set(d.ids)) and (d.dates[1:] > d.dates[:-1]).all()
    assert all(len(v) == n and np.isfinite(v).all() for v in (d.x, d.events, d.pivot))
    assert d.issued.shape == d.ok.shape and np.array_equal(d.ok, d.issued != "")
    if d.group == "finance":
        assert d.ok.all() and (d.issued <= d.cut[:, None]).all() and (d.cut < d.dates).all()
        np.testing.assert_array_equal(d.cut[1:].astype("datetime64[D]"), d.dates[:-1].astype("datetime64[D]"))
        np.testing.assert_array_equal(d.pivot, d.events[:, 0])
    else:
        assert (d.cut == d.dates).all() and ((d.issued < d.cut[:, None]) | ~d.ok).all()
    d.k = 3 if d.group == "finance" else 2
    d.sessions = tokyo_sessions(d.cut, d.dates) if ds.endswith("_nikkei") else np.ones(n, dtype=int)
    return d


def train_labels(ds, count=None):
    """Training supervision for a source only. Does not read validation labels."""
    if ds in EARLY:
        assert count is None or count == ba.A
        return ba.outcomes(ba.OUT, ds.removeprefix("early_"), "train").astype(np.int64)
    if count is not None:
        with ZipFile(_encoder(ds)) as z, z.open("train_y.npy") as f:
            assert np.lib.format.read_magic(f) == (1, 0)
            shape, _, dtype = np.lib.format.read_array_header_1_0(f)
            assert len(shape) == 1 and dtype.kind in "ui" and 0 < count <= shape[0]
            return np.frombuffer(f.read(count * dtype.itemsize), dtype=dtype, count=count).astype(np.int64)
    with np.load(_encoder(ds), allow_pickle=False) as z:
        y = z["train_y"]
        assert y.shape == z["tr"].shape
        return y.astype(np.int64)


def cal_labels(ds):
    """Only decode the chronological first half of validation. No early-market calibration."""
    if ds in EARLY:
        raise ValueError("Early-market calibration would overlap the weather period")
    with ZipFile(_encoder(ds)) as z, z.open("val_y.npy") as f:
        assert np.lib.format.read_magic(f) == (1, 0)
        shape, _, dtype = np.lib.format.read_array_header_1_0(f)
        assert len(shape) == 1 and dtype.kind in "ui"
        n = shape[0] // 2
        return np.frombuffer(f.read(n * dtype.itemsize), dtype=dtype, count=n).astype(np.int64)
