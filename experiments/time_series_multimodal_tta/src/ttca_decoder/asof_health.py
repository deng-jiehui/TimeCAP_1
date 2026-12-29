"""Restore the prior 20 calendar weeks without moving a target to another split.

Use the released measurement series, never a test outcome file. Calendar time
does not certify the actual release time of a retrospective weekly observation.
"""
import pickle
from types import SimpleNamespace

import numpy as np

import ground_data as gd


WINDOW = 20
THRESHOLD = 7.84


def _source():
    with (gd.ROOT / "dataset/healthcare/time_series_mortality.pkl").open("rb") as f:
        raw = pickle.load(f)

    def day(s):
        season, week = s.split()
        return gd.calendar(int(season[:4]) + int(int(week) < 40), int(week))

    days = np.array([day(s) for s in raw[:, 0]], dtype="datetime64[D]")
    assert (np.diff(np.sort(days)) == np.timedelta64(7, "D")).all()
    return raw, days


def clean_ids():
    """Original test IDs with all original history dates before the target.

    This checks the query windows only, not original training or publication lag.
    Some of the 49 original windows still contain gaps or out-of-order weeks.
    """
    _, days = _source()
    n = len(days) - WINDOW
    test = np.arange(n - n // 5, n)
    prior = days[test[:, None] + np.arange(WINDOW)]
    allowed = (prior < days[test + WINDOW, None]).all(1)
    assert allowed.sum() == 49
    return np.char.add(gd.MORT + "_", test[allowed].astype(str))


def repair(d):
    """Rebuild calendar history for an original paper_evidence.load record.

    Keep training and validation labels by original row ID. Drop training
    targets without a full prior window and validation targets outside the
    open interval between the last training and the first test date.
    Reorder within splits and preserve the full original test ID/date pairs.
    """
    if d.ds != gd.MORT:
        raise ValueError("Expected the original mortality task")
    raw, days = _source()
    n = len(days) - WINDOW
    np.testing.assert_array_equal(d.ids, np.char.add(gd.MORT + "_", np.arange(n).astype(str)))
    np.testing.assert_array_equal(d.dates, days[WINDOW:].astype(str))
    np.testing.assert_array_equal(np.r_[d.tr, d.val, d.test], np.arange(n))
    assert (len(d.tr), len(d.val), len(d.test)) == (225, 75, 75)

    order = days.argsort()
    clock = days[order]
    target = days[WINDOW:]
    pos = np.searchsorted(clock, target)
    train = d.tr[pos[d.tr] >= WINDOW]
    val = d.val[(target[d.val] > target[train].max()) &
                (target[d.val] < target[d.test].min())]
    assert (len(train), len(val)) == (212, 54)
    rows = np.concatenate([ix[target[ix].argsort()] for ix in (train, val, d.test)])
    assert (np.diff(target[rows]) > np.timedelta64(0, "D")).all()
    preceding = pos[rows, None] - np.arange(WINDOW, 0, -1)
    assert preceding.min() >= 0
    periods = order[preceding]
    np.testing.assert_array_equal(target[rows, None] - days[periods],
                                  np.broadcast_to(7 * np.arange(WINDOW, 0, -1).astype("timedelta64[D]"),
                                                  periods.shape))
    # Match the float32 input precision of paper_encoder.inputs, then use
    # float64 for downstream feature construction like paper_evidence.load.
    x = raw[periods, 1:].astype(np.float32).astype(float)
    tr, va, test = np.split(np.arange(len(rows)), [len(train), len(train) + len(val)])
    assert np.isfinite(x).all()
    train_y = d.train_y[rows[tr]]
    val_y = d.val_y[rows[va] - len(d.tr)]
    # The next selected row may skip weeks. Only access the measurement of
    # each training target itself, never take another window as a proxy.
    actual = raw[rows[tr] + WINDOW, 4].astype(np.float32).astype(float) - THRESHOLD
    np.testing.assert_array_equal(actual > 0, train_y)
    h = x[:, :, 3]
    gap = h[:, -1] - THRESHOLD
    compact = gd.scaled(np.c_[gap, h[:, -1] - h[:, -2], h[:, -1] - h[:, -4], np.sign(gap)], tr)
    return SimpleNamespace(ds=d.ds, group=d.group, k=d.k, ids=d.ids[rows], dates=d.dates[rows],
                           tr=tr, val=va, test=test, train_y=train_y, val_y=val_y, x=x,
                           actual=actual, compact=compact, q=np.r_[va, test], original_rows=rows)
