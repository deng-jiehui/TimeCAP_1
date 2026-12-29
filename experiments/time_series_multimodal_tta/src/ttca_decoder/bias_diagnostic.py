"""Diagnostics for frozen three-class forecasts. No outcome loading or model selection.

Each task follows ground_score.evaluate plus trace['prob_' + arm] of shape
(3, N, 3) ordered down, neutral, up. All scores and counts are means over
the three fitted seeds. Differences are arm minus flat. Smaller three-class
Brier (sum of squared errors per example) is better. Direction is evaluated
on *true* tails, with a 0.5 tie if the model puts zero mass on both tails.
The date blocks are resampled before conditioning. Both nulls condition on
the true tail dates and counts and hold the complete forecasts fixed.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from ground_score import _clock, _integer, _labels, _weights


ARMS = ("flat", "instant_flat", "state", "us_flat", "lagged_flat", "no_llm", "logit", "lr")
METRICS = ("risk", "direction", "brier")


def _auc(y, score, w):
    """Weighted pairwise AUC, half credit for equal scores. Missing classes give NaN."""
    out = np.full(len(w), np.nan)
    if not y.any() or y.all():
        return out
    order = np.argsort(score)
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(score[order]))]
    for i in range(0, len(w), 256):
        x = w[i:i+256, order]
        pos = np.add.reduceat(x * y[order], starts, axis=1)
        neg = np.add.reduceat(x * ~y[order], starts, axis=1)
        wins = (pos * (neg.cumsum(1) - .5 * neg)).sum(1)
        den = pos.sum(1) * neg.sum(1)
        np.divide(wins, den, where=den > 0, out=out[i:i+256])
    return out


def _scores(y, p, w, wt):
    tail = y != 1
    risk = p[:, :, 0] + p[:, :, 2]
    up = np.divide(p[:, :, 2], risk, out=np.full_like(risk, .5), where=risk > 0)[:, tail]
    brier = ((p - np.eye(3)[y]) ** 2).sum(2)
    scores = np.array([[_auc(tail, r, w), _auc(y[tail] == 2, u, wt), w @ b / len(y)]
                       for r, u, b in zip(risk, up, brier)])
    return scores, up


def _summary(scores):
    row = {}
    for name, values in zip(METRICS, scores.transpose(1, 0, 2)):
        point = values[:, 0]
        boot = values[:, 1:].mean(0)
        valid = boot[np.isfinite(boot)]
        lo, hi = np.quantile(valid, [.025, .975]) if valid.size else (np.nan, np.nan)
        row.update({name: point.mean(), name + "_std": point.std(ddof=1),
                    name + "_lo": lo, name + "_hi": hi, name + "_n": valid.size})
    return row


def _null(y, up, seed):
    """Centered rank sums preserve ties exactly across the three forecast seeds."""
    sign = (y[y != 1] == 2).astype(np.int64)
    n, m = len(sign), int(sign.sum())
    row = dict(arm="flat", tails=n, up=m, down=n-m, seed=seed)
    if m == 0 or m == n:
        return dict(row, direction=np.nan, perm_n=0, perm_p=np.nan, perm_p_two=np.nan,
                    shift_n=0, shift_p=np.nan, shift_p_two=np.nan)
    ranks = sum((2 * rankdata(s) - (n + 1)).astype(np.int64) for s in up)
    observed = int(sign @ ranks)
    row["direction"] = .5 + observed / (2 * len(up) * m * (n - m))
    # Random permutations use a plus-one correction. Exhaustive shifts include
    # the observed ordering exactly once at offset zero, so no extra draw.
    rng = np.random.default_rng(seed)
    perm = np.concatenate([rng.permuted(np.broadcast_to(sign, (250, n)), axis=1) @ ranks
                           for _ in range(40)])
    shift = np.array([np.roll(sign, k) @ ranks for k in range(n)])
    for name, scores, add in (("perm", perm, 1), ("shift", shift, 0)):
        row[name + "_n"] = len(scores)
        row[name + "_p"] = (add + (scores >= observed).sum()) / (len(scores) + add)
        row[name + "_p_two"] = (add + (abs(scores) >= abs(observed)).sum()) / (len(scores) + add)
    return row


def _counts(y, pred):
    tail, called = y != 1, pred != 1
    hit = tail & called
    masks = dict(tp=hit, fp=~tail & called, fn=tail & ~called, tn=~tail & ~called,
                 dir_correct=hit & (y == pred), dir_wrong=hit & (y != pred),
                 pred_down=pred == 0, pred_neutral=pred == 1, pred_up=pred == 2,
                 correct_down=(pred == 0) & (y == 0), correct_up=(pred == 2) & (y == 2))
    return {key: value.sum(1).mean() for key, value in masks.items()}


@threadpool_limits.wrap(limits=1, user_api="blas")
def diagnose(tasks, dest, block=3, reps=5000, seed=2026):
    """Write ranking.csv, counts.csv and null.csv. Return their lists of records.

    Null p values use the upper tail for above-chance ranking. The _p_two
    fields use the absolute deviation from 0.5. Shifts rotate the ordered
    direction sequence over true tail dates. Undefined AUCs remain NaN.
    """
    block, reps, seed = (_integer(block, "block", 1), _integer(reps, "reps", 1),
                         _integer(seed, "seed", 0))
    ranking, counts, null = [], [], []
    if not tasks or not set(tasks) <= {"finance_sp500", "finance_nikkei"}:
        raise ValueError("Expected finance tasks")
    for ds, t in sorted(tasks.items()):
        n = len(_clock(t["dates"])[0])
        if t["n_classes"] != 3 or "prob_flat" not in t["trace"]:
            raise ValueError("Need three classes and flat reference probabilities")
        y = _labels(t["y"], (n,), 3)
        w, _ = _weights(n, block, {ds: np.arange(n)}, reps, np.random.default_rng(seed))
        wt = w[:, y != 1]
        base = dict(task=ds, n=n, tails=int((y != 1).sum()))
        for arm in ARMS:
            key = "prob_" + arm
            if key not in t["trace"]:
                continue
            p = np.asarray(t["trace"][key], dtype=float)
            if (p.shape != (3, n, 3) or not np.isfinite(p).all() or p.min() < -1e-10
                    or not np.allclose(p.sum(2), 1., rtol=0., atol=1e-6)):
                raise ValueError(f"Invalid probabilities for {ds}/{arm}")
            pred = _labels(t["pred"][arm], (3, n), 3)
            scores, up = _scores(y, np.clip(p, 0., 1.), w, wt)
            if arm == "flat":
                reference = scores
                null.append(dict(task=ds, **_null(y, up, seed)))
                np.testing.assert_allclose(null[-1]["direction"], scores[:, 1, 0].mean(), atol=1e-12)
            row = dict(base, arm=arm, block=block, reps=reps, seed=seed, **_summary(scores))
            for k, v in _summary(scores - reference).items():
                metric, sep, suffix = k.partition("_")
                row[metric + "_delta" + sep + suffix] = v
            ranking.append(row)
            counts.append(dict(base, arm=arm, **_counts(y, pred)))
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in (("ranking", ranking), ("counts", counts), ("null", null)):
        with (dest / f"{name}.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return ranking, counts, null
