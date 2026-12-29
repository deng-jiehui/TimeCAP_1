"""Label access is isolated here and follows a verified forecast seal."""

import csv
import zipfile
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, rankdata

from events import ARMS, PRIMARY, EXTRA
from inputs import SEED, WINDOWS, QUESTIONS, bounds, digest, publish, read, sha

REPS = 20000
BLOCKS = (4, 8, 16)
METRICS = ("f1", "kappa", "ba", "accuracy")


def table(path, rows):
    s = StringIO(newline="")
    writer = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return publish(path, s.getvalue())


def matrices(y, labels, k, weights):
    """Return draws x arms x metrics. Use the same fixed class set even on single-class weeks."""
    n = len(y)
    indic = np.eye(k * k)[y[:, None] * k + labels.T].reshape(n, -1)
    cm = (weights @ indic).reshape(len(weights), len(labels), k, k)
    true, guess = cm.sum(-1), cm.sum(-2)
    hits = np.diagonal(cm, axis1=-2, axis2=-1)
    f1 = (2 * hits / np.maximum(1, true + guess)).mean(-1)
    ba = (hits / np.maximum(1, true)).sum(-1) / (true > 0).sum(-1)
    ch = (true * guess).sum(-1)
    kappa = (n * hits.sum(-1) - ch) / np.maximum(n**2 - ch, 1)
    return np.stack([f1, kappa, ba, hits.sum(-1) / n], axis=-1)


def auc(y, probs):
    k = probs.shape[-1]
    if len(set(y)) < k:
        return None
    values = []
    for c in range(k):
        positive = y == c
        count = int(positive.sum())
        values.append(
            (rankdata(probs[:, c])[positive].sum() - count * (count + 1) / 2) / (count * (len(y) - count))
        )
    return float(np.mean(values))


def permutation(y, pred, k):
    # With fixed true and predicted margins, kappa is monotone in correct predictions.
    rng = np.random.default_rng(SEED)
    hits = (y == pred).sum()
    p = (1 + sum(int((y == rng.permutation(pred)).sum() >= hits) for _ in range(10000))) / 10001
    valid = len(set(y)) == k and p < 0.05
    return dict(
        permutations=10000,
        permutation_p=p,
        role="informative" if valid else "negative control",
        predicted=np.bincount(pred, minlength=k).tolist(),
    )


def calibration_labels(path, lo, hi):
    # Stop at the middle fifth. Do not deserialize the locked final fifth of train_y.
    with zipfile.ZipFile(path) as z, z.open("train_y.npy") as f:
        assert np.lib.format.read_magic(f) == (1, 0)
        shape, _, dtype = np.lib.format.read_array_header_1_0(f)
        assert len(shape) == 1 and (lo, hi) == bounds(shape[0], shape[0], "cal")
        assert np.issubdtype(dtype, np.integer)
        f.seek(lo * dtype.itemsize, 1)
        return np.frombuffer(f.read((hi - lo) * dtype.itemsize), dtype=dtype)


def checked_labels(stage, groups, forecast, seal):
    assert stage in ("cal", "history") and seal["forecast"] == sha(forecast)
    result = read(forecast)
    assert list(result) == list(groups)
    targets = {}
    for task, rows in groups.items():
        ids = [r.uid for r in rows]
        assert result[task]["ids"] == ids and result[task]["dates"] == [r.date for r in rows]
        assert len(set(ids)) == len(ids)
        assert tuple(result[task]["probs"]) == (("base",) if stage == "cal" else ARMS)
        for name, v in result[task]["probs"].items():
            p = np.array(v)
            assert (
                p.shape == (len(rows), len(rows[0].info.labels)) and np.isfinite(p).all() and p.min() >= 0
            )
            np.testing.assert_allclose(p.sum(-1), 1, atol=1e-10, rtol=0)
    # No access to the locked selection or paper test. Only labels for these IDs leave the loader.
    for task, rows in groups.items():
        path = WINDOWS / "encoder" / (task + ".npz")
        with np.load(path, allow_pickle=False) as a:
            m = len(a["tr"])
            lo, hi = bounds(m, len(a["ids"]), stage)
            assert a["ids"][lo:hi].tolist() == result[task]["ids"]
            if stage == "cal":
                y = calibration_labels(path, lo, hi)
            else:
                assert lo == m and sha(forecast) == seal["forecast"]
                y = a["valid_y"]
            assert y.shape == (len(rows),) and np.isin(y, np.arange(len(rows[0].info.labels))).all()
            targets[task] = y.astype(int)
    return result, targets


def time_blocks(dates, calendar, block, reps):
    """Joint circular blocks on coincident calendar spans, across all arms."""
    rng = np.random.default_rng(SEED)
    result = {t: np.zeros((reps + 1, len(d)), dtype=np.int16) for t, d in dates.items()}
    for family in sorted(set(calendar.values())):
        loc = {t: {d: i for i, d in enumerate(days)} for t, days in dates.items() if calendar[t] == family}
        spans = []
        for d in sorted(set().union(*(set(v) for v in loc.values()))):
            active = tuple(t for t in loc if d in loc[t])
            if not spans or active != spans[-1][0]:
                spans.append((active, []))
            spans[-1][1].append(d)
        for active, days in spans:
            n = len(days)
            size = min(n, block)
            starts = rng.integers(n, size=(reps, (n + size - 1) // size))
            ix = ((starts[..., None] + np.arange(size)) % n).reshape(reps, -1)[:, :n]
            counts = np.bincount((ix + np.arange(reps)[:, None] * n).ravel(), minlength=reps * n).reshape(
                reps, n
            )
            for t in active:
                result[t][1:, [loc[t][d] for d in days]] = counts
    for w in result.values():
        w[0] = 1
        assert np.all(w.sum(axis=1) == w.shape[1])
    return result


def correct_test(a, b):
    fix = int((a & ~b).sum())
    harm = int((b & ~a).sum())
    return dict(
        fixes=fix, harms=harm, mcnemar_p=float(binomtest(fix, fix + harm).pvalue) if fix + harm else 1.0
    )


def paired(draws, correct, block):
    rows = []
    for t, dist in draws.items():
        for left, right in PRIMARY + EXTRA:
            i, j = ARMS.index(left), ARMS.index(right)
            test = correct_test(correct[t][i], correct[t][j])
            delta = dist[:, i] - dist[:, j]
            low, high = np.quantile(delta[1:], [0.025, 0.975], axis=0)
            adjusted = 0.025 / len(PRIMARY)
            lo, hi = np.quantile(delta[1:], [adjusted, 1 - adjusted], axis=0)
            for col, key in enumerate(METRICS):
                primary = (left, right) in PRIMARY and key == "f1" and t == "equal7"
                rows.append(
                    dict(
                        dataset=t,
                        n=correct[t].shape[1],
                        left=left,
                        right=right,
                        metric=key,
                        block=block,
                        center=delta[0, col],
                        low=low[col],
                        high=high[col],
                        sim_low=lo[col] if primary else None,
                        sim_high=hi[col] if primary else None,
                        **test,
                    )
                )
    return rows


def evaluate(data, targets, calendar, stage, reps=REPS):
    roles = ("base",) if stage == "cal" else ARMS
    rows, comparisons = [], []
    dates = {t: v["dates"] for t, v in data.items()}
    estimates = {}
    correctness = {}
    for t, y in targets.items():
        p = np.stack([data[t]["probs"][role] for role in roles])
        k = p.shape[-1]
        pred = p.argmax(-1)
        scores = matrices(y, pred, k, np.ones((1, len(y))))[0]
        estimates[t] = (pred, k)
        correctness[t] = pred == y
        for i, role in enumerate(roles):
            extra = permutation(y, pred[i], k) if stage == "cal" else {}
            rows.append(
                dict(
                    dataset=t,
                    arm=role,
                    n=len(y),
                    support=np.bincount(y, minlength=k).tolist(),
                    **dict(zip(METRICS, scores[i], strict=True)),
                    auroc=auc(y, p[i]),
                    **extra,
                )
            )
    if stage == "cal":
        return rows, []
    correctness["equal7"] = np.concatenate(list(correctness.values()), axis=1)
    for role in roles:
        subset = [r for r in rows if r["arm"] == role]
        avg = {
            k: np.mean([r[k] for r in subset]) if all(r[k] is not None for r in subset) else None
            for k in (*METRICS, "auroc")
        }
        rows.append(dict(dataset="equal7", arm=role, n=sum(r["n"] for r in subset), support=None, **avg))
    for block in BLOCKS:
        weights = time_blocks(dates, calendar, block, reps)
        draws = {t: matrices(y, *estimates[t], weights[t]) for t, y in targets.items()}
        draws["equal7"] = np.mean(list(draws.values()), axis=0)
        comparisons.extend(paired(draws, correctness, block))
    return rows, comparisons


def grade(folder: Path, stage, groups, seal):
    marker = folder / "scored.json"
    if marker.exists():
        record = read(marker)
        assert record["seal"] == digest(seal) and all(
            sha(folder / f) == v for f, v in record["files"].items()
        )
        return
    result, targets = checked_labels(stage, groups, folder / "forecasts.json", seal)
    calendar = {v["file"]: v["calendar"] for v in read(QUESTIONS)}
    rows, comparisons = evaluate(result, targets, calendar, stage)
    files = {"metrics.csv": table(folder / "metrics.csv", rows)}
    if stage == "cal":
        for r in rows:
            print(
                "preflight",
                r["dataset"],
                "kappa",
                round(r["kappa"], 4),
                "BA",
                round(r["ba"], 4),
                "permutation p",
                round(r["permutation_p"], 5),
                r["role"],
                flush=True,
            )
    else:
        files["paired.csv"] = table(folder / "paired.csv", comparisons)
    publish(marker, dict(stage=stage, seal=digest(seal), files=files, n=sum(map(len, groups.values()))))
