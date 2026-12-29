"""Paired proper scores for frozen probabilities. Contains no data readers."""
import hashlib
from collections import defaultdict
from numbers import Integral

import numpy as np
from threadpoolctl import threadpool_limits

from ground_score import _clock, _integer, _labels, _weights


METRICS = ("brier", "nll", "rps")


def paired(tasks, pairs, blocks, reps=5000, seed=2026):
    """Report new minus reference losses, so negative values favor the new model.

    Use the same chronological union calendars, block draws and per-task
    normalization as ground_score.evaluate. Average losses over seeds, never
    the probabilities. Only arms present for every task enter the equal mean.
    """
    reps = _integer(reps, "reps", 1)
    seed = _integer(seed, "seed", 0)
    equal = f"equal{len(tasks)}"
    if not tasks or {equal, "pooled"} & tasks.keys():
        raise ValueError("Empty tasks or reserved dataset identifier")
    pairs = list(pairs)
    if len({f"{a}-{b}" for a, b in pairs}) != len(pairs):
        raise ValueError("Duplicate contrast names")
    groups, clocks = defaultdict(dict), {}
    for ds, t in sorted(tasks.items()):
        group = t.get("group", ds.split("_")[0])
        dates, is_index = _clock(t["dates"])
        if clocks.setdefault(group, is_index) != is_index:
            raise ValueError("Mixed index keys and dates within a calendar group")
        groups[group][ds] = dates
    shared = sorted(set.intersection(*(set(t["prob"]) for t in tasks.values())))
    scores, diff = {}, {}
    config = dict(bootstrap_seed=seed, reps=reps, aggregate=equal,
                  bootstrap="paired circular blocks on union dates per group, percentile 95%",
                  score="Brier sum over classes, natural log loss floored at probability 1e-12, "
                        "RPS mean over K-1 thresholds. Lower is better. Differences are first minus second.",
                  groups={}, tasks={}, pairs=[list(pair) for pair in pairs])
    totals = {a: (np.zeros((3, 3)), np.zeros((reps, 3))) for a in shared}

    def summary(point, boot=None):
        result = {}
        for j, key in enumerate(METRICS):
            v = point[:, j]
            entry = dict(seeds=v.tolist(), mean=float(v.mean()), std=float(v.std(ddof=1)) if np.ptp(v) else 0.)
            if boot is not None:
                entry["ci"] = np.quantile(boot[:, j], [.025, .975]).tolist()
            result[key] = entry
        return result

    def record(name, results):
        scores[name] = {a: summary(point) for a, (point, draws) in results.items()}
        diff[name] = {f"{a}-{b}": summary(results[a][0] - results[b][0], results[a][1] - results[b][1])
                      for a, b in pairs if a in results and b in results}

    def measure(prob, y, k, weights):
        p = np.asarray(prob, dtype=np.float64)
        if (p.shape != (3, len(y), k) or not np.isfinite(p).all() or (p < 0).any()
                or (p > 1).any() or not np.allclose(p.sum(-1), 1., rtol=0., atol=1e-6)):
            raise ValueError(f"Expected probability simplex of shape (3, {len(y)}, {k})")
        residual = p - np.eye(k)[y]
        brier = np.square(residual).sum(-1)
        nll = -np.log(np.maximum(p[:, np.arange(len(y)), y], 1e-12))
        rps = np.square(residual[..., :-1].cumsum(-1)).mean(-1)
        losses = np.stack([brier, nll, rps], axis=-1)
        return losses.mean(1), weights @ losses.mean(0)

    with threadpool_limits(limits=1, user_api="blas"):
        for offset, (group, calendars) in enumerate(sorted(groups.items())):
            union = np.unique(np.concatenate(list(calendars.values())))
            members = {ds: np.searchsorted(union, t) for ds, t in calendars.items()}
            block = blocks if isinstance(blocks, Integral) else blocks[group]
            block = _integer(block, "block", 1)
            w, dropped = _weights(len(union), block, members, reps, np.random.default_rng(seed + offset))
            config["groups"][group] = dict(tasks=list(members), seed=seed + offset, block=block,
                                           dates=len(union), rejected_empty=dropped,
                                           weights_sha256=hashlib.sha256(w.astype("<i4").tobytes()).hexdigest())
            for ds, loc in members.items():
                t = tasks[ds]
                k = _integer(t["n_classes"], "n_classes", 2)
                y = _labels(t["y"], (len(loc),), k)
                weights = np.ascontiguousarray(w[1:, loc])
                weights /= weights.sum(1, keepdims=True)
                values = {a: measure(p, y, k, weights) for a, p in sorted(t["prob"].items())}
                record(ds, values)
                config["tasks"][ds] = dict(n=len(loc), arms=list(values), counts=np.bincount(y, minlength=k).tolist())
                for a in shared:
                    for total, stat in zip(totals[a], values[a]):
                        total += stat
    record(equal, {a: (point / len(tasks), draws / len(tasks)) for a, (point, draws) in totals.items()})
    return dict(config=config, scores=scores, pairs=diff)
