"""Paired scoring of frozen, aligned forecasts. No data access or model selection.

evaluate(tasks, pairs, block_sizes, reps=5000, seed=2026,
         seeds=(2022, 2023, 2024), primary=None)

tasks[dataset] holds:
  y: [N] truth, dates: [N] distinct increasing dates or aligned integer indices,
  n_classes: 2 or 3, pred: {arm: [3, N] discrete predictions},
  group: optional calendar group (default dataset prefix before '_').
All series must already be aligned by sample ID. Supply different group names
for series with incomparable clocks. block_sizes is an integer or a mapping
from group to frozen block length in distinct observed dates on its union clock.
primary[dataset][arm] optionally supplies one predeclared [N] decision vector
for McNemar. If omitted, use the first seed. Scores and intervals use the
average of the three per-seed metrics, never pooled seed replications.

Scores in native units. For pairs=[('new','old')], look up differences at
result['pairs'][dataset]['new-old'][metric], metric in f1/kappa/ba.
The equal-weight score key is 'equal7' for seven datasets, 'equalN' otherwise.
The separate 'pooled' entry only counts discordant decisions across samples.
"""

import hashlib
from collections import defaultdict
from numbers import Integral

import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits


METRICS = ("f1", "kappa", "ba")


def _integer(v, name, minimum):
    if isinstance(v, bool) or not isinstance(v, Integral) or v < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(v)


def _labels(values, shape, k):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in "buif" or not np.isin(a, np.arange(k)).all():
        raise ValueError(f"Expected integer labels in [0, {k}) of shape {shape}")
    return a.astype(np.int64)


def _clock(values):
    a = np.asarray(values)
    if not a.size or a.ndim != 1:
        raise ValueError("dates must be a nonempty vector")
    is_index = a.dtype.kind in "ui"
    if is_index:
        a = a.astype(np.int64)
    else:
        if a.dtype.kind not in "MOSU":
            raise ValueError("dates must be calendar dates or integer indices")
        a = a.astype("datetime64[D]")
        if np.isnat(a).any():
            raise ValueError("Missing date")
    if not np.all(a[1:] > a[:-1]):
        raise ValueError("Each task must have distinct chronological dates")
    return a, is_index


def _weights(length, block, members, reps, rng):
    """One circular paired draw per group, conditional on nonempty task support."""
    if block > length:
        raise ValueError("Frozen block size exceeds calendar length")
    count = (length + block - 1) // block
    w = np.ones((reps + 1, length), dtype=np.float64)
    # First row is the original sample. Rows 1..reps are shared replicates.
    done = discarded = 0
    support = np.zeros((length, len(members)), dtype=np.float64)
    for j, loc in enumerate(members.values()):
        support[loc, j] = 1.
    while done < reps:
        batch = min(512, reps - done)
        start = rng.integers(length, size=(batch, count))
        idx = (start[:, :, None] + np.arange(block)).reshape(batch, -1)[:, :length] % length
        offsets = length * np.arange(batch)[:, None]
        draw = np.bincount((idx + offsets).ravel(), minlength=batch * length).reshape(batch, length)
        good = (draw @ support > 0).all(axis=1)
        used = int(good.sum())
        w[done + 1:done + 1 + used] = draw[good]
        done += used
        discarded += batch - used
        if discarded > max(4096, reps * 10):
            raise ValueError("Insufficient overlapping dates to form nonempty paired draws")
    return w, discarded


def _measure(y, predictions, k, weights):
    """Compute all candidate and seed metrics from weighted class counts."""
    arms, n_seeds, n = predictions.shape
    truth = y[:, None] == np.arange(k)
    estimates = predictions.reshape(-1, n).T[:, :, None] == np.arange(k)
    correct = estimates & truth[:, None, :]
    design = np.ascontiguousarray(np.column_stack(
        [truth, estimates.reshape(n, -1), correct.reshape(n, -1)]), dtype=np.float64)
    avg = np.empty((len(weights), arms, len(METRICS)))
    missing = 0
    for i in range(0, len(weights), 512):
        counts = weights[i:i + 512] @ design
        observed = counts[:, None, :k]
        predicted, tp = np.split(counts[:, k:].reshape(len(counts), -1, k), 2, axis=1)
        total = observed.sum(axis=2)
        chance_n2 = (observed * predicted).sum(axis=2)
        den = total ** 2 - chance_n2
        f1 = (2 * tp / np.maximum(observed + predicted, 1)).mean(axis=2)
        kappa = (tp.sum(axis=2) * total - chance_n2) / np.maximum(den, 1)
        ba = (tp / np.maximum(observed, 1)).sum(axis=2) / (observed > 0).sum(axis=2)
        m = np.stack([f1, kappa, ba], axis=-1).reshape(len(counts), arms, n_seeds, -1)
        if i == 0:
            point = m[0].copy()
        avg[i:i + len(counts)] = m.mean(axis=2)
        missing += int((observed[int(i == 0):] == 0).any(axis=2).sum())
    return point, avg[1:], missing


def _summary(point, boot=None):
    out = {}
    bounds = np.quantile(boot, [.025, .975], axis=0) if boot is not None else None
    for j, name in enumerate(METRICS):
        values = point[:, j]
        v = dict(seeds=values.tolist(), mean=float(values.mean()),
                 std=float(values.std(ddof=1)) if np.ptp(values) else 0.)
        if bounds is not None:
            v["ci"] = bounds[:, j].tolist()
        out[name] = v
    return out


def _mcnemar(discordant):
    def item(row):
        a, b = map(int, row)
        p = binomtest(a, a + b, .5, alternative="two-sided").pvalue if a + b else 1.
        return dict(corrected=a, hurt=b, p=float(p))
    return dict(primary=item(discordant[0]), seeds=[item(x) for x in discordant[1:]])


def evaluate(tasks, pairs, block_sizes, reps=5000, seed=2026,
             seeds=(2022, 2023, 2024), primary=None):
    """Return JSON-compatible point estimates, paired intervals and exact tests."""
    reps = _integer(reps, "reps", 1)
    seed = _integer(seed, "seed", 0)
    seeds = [_integer(v, "training seed", 0) for v in seeds]
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Three distinct training seeds required")
    equal = f"equal{len(tasks)}"
    if not tasks or {equal, "pooled"} & tasks.keys():
        raise ValueError("Empty tasks or reserved dataset identifier")
    arms = sorted(next(iter(tasks.values()))["pred"])
    pairs = list(pairs)
    contrasts = {f"{a}-{b}": (arms.index(a), arms.index(b)) for a, b in pairs}
    if not arms or len(contrasts) != len(pairs):
        raise ValueError("Empty method set or duplicate contrast names")
    groups = defaultdict(dict)
    group_clock = {}
    for ds, task in sorted(tasks.items()):
        if sorted(task["pred"]) != arms:
            raise ValueError(f"Method set mismatch: {ds}")
        group = task.get("group", ds.split("_")[0])
        clock, is_index = _clock(task["dates"])
        if group_clock.setdefault(group, is_index) != is_index:
            raise ValueError("Mixed index keys and dates within a calendar group")
        groups[group][ds] = clock
    config = dict(bootstrap_seed=seed, reps=reps, training_seeds=seeds,
                  primary="provided" if primary is not None else seeds[0],
                  bootstrap="paired circular blocks on union dates per group, percentile 95%",
                  score="fixed-label macro F1; kappa zero if undefined; BA over observed labels",
                  aggregate=equal, groups={}, tasks={}, pairs=[list(p) for p in pairs])
    scores, differences = {}, {}
    pooled = {key: np.zeros((4, 2), dtype=int) for key in contrasts}
    p_total = np.zeros((len(arms), 3, len(METRICS)))
    b_total = np.zeros((reps, len(arms), len(METRICS)))

    def store(ds, p, b):
        scores[ds] = {arm: _summary(p[i]) for i, arm in enumerate(arms)}
        differences[ds] = {key: _summary(p[i] - p[j], b[:, i] - b[:, j])
                           for key, (i, j) in contrasts.items()}

    with threadpool_limits(limits=1, user_api="blas"):
        for offset, (group, calendars) in enumerate(sorted(groups.items())):
            union = np.unique(np.concatenate(list(calendars.values())))
            members = {ds: np.searchsorted(union, days) for ds, days in calendars.items()}
            block = block_sizes if isinstance(block_sizes, Integral) else block_sizes[group]
            block = _integer(block, "block", 1)
            rng = np.random.default_rng(seed + offset)
            w, dropped = _weights(len(union), block, members, reps, rng)
            config["groups"][group] = dict(tasks=list(members), seed=seed + offset,
                                           block=block, dates=len(union), rejected_empty=dropped,
                                           weights_sha256=hashlib.sha256(w.astype("<i4").tobytes()).hexdigest())
            for ds, loc in members.items():
                task, n = tasks[ds], len(loc)
                k = _integer(task["n_classes"], "n_classes", 2)
                y = _labels(task["y"], (n,), k)
                pred = _labels([task["pred"][a] for a in arms], (len(arms), 3, n), k)
                main = pred[:, 0] if primary is None else _labels(
                    [primary[ds][a] for a in arms], (len(arms), n), k)
                correct = np.concatenate((main[:, None], pred), axis=1) == y
                p, b, missing = _measure(y, pred, k, np.ascontiguousarray(w[:, loc]))
                config["tasks"][ds] = dict(n=n, counts=np.bincount(y, minlength=k).tolist(),
                                           missing_class_draws=missing)
                store(ds, p, b)
                p_total += p
                b_total += b
                for key, (i, j) in contrasts.items():
                    dist = np.stack(((correct[i] & ~correct[j]).sum(axis=1),
                                     (~correct[i] & correct[j]).sum(axis=1)), axis=1)
                    pooled[key] += dist
                    differences[ds][key]["mcnemar"] = _mcnemar(dist)
    store(equal, p_total / len(tasks), b_total / len(tasks))
    differences["pooled"] = {name: {"mcnemar": _mcnemar(x)} for name, x in pooled.items()}
    return dict(config=config, scores=scores, pairs=differences)
