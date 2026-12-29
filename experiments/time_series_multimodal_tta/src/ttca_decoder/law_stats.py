"""Paired analysis of one frozen ablation panel. No data or model loader.

All point differences are full minus the reference. The chronological bootstrap
conditions on the three fitted seed models. A positive RPS change is a loss.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ground_score import METRICS as HARD, _clock, _weights, evaluate
from unify_stats import METRICS as SOFT, paired

SEEDS = (2022, 2024, 2026)
REPS = 5000
SEED = 2026


def _holm(raw):
    """Step-down adjusted p-values in the prespecified family only."""
    order = sorted(raw, key=raw.get)
    running = 0.
    adjusted = {}
    for rank, name in enumerate(order):
        p = raw[name]
        if not 0 <= p <= 1:
            raise ValueError(f"Invalid p-value for {name}")
        running = max(running, (len(order) - rank) * p)
        adjusted[name] = min(1., running)
    return adjusted


def _check(tasks, group, primary):
    if not tasks:
        raise ValueError("Empty task mapping")
    arms = set(next(iter(tasks.values()))["pred"])
    if "full" not in arms or len(arms) < 2:
        raise ValueError("Need full and at least one control")
    if len(primary) != len(set(primary)) or not set(primary) <= arms - {"full"}:
        raise ValueError("Invalid or repeated primary comparison")
    for ds, t in tasks.items():
        if t["group"] != group or set(t["pred"]) != arms or t["n_classes"] != 3:
            raise ValueError(f"Unaligned experimental arms or group for {ds}")
        probs = set(t["prob"])
        if not ({"full", *primary} <= probs <= arms):
            raise ValueError(f"Missing primary or unmatched probability for {ds}")
        n = len(t["dates"])
        if (len(t["ids"]) != n or len(set(t["ids"])) != n or len(t["stamp"]) != n
                or np.asarray(t["dates"]).dtype.kind not in "iu"):
            raise ValueError(f"IDs, timestamps and integer calendar expected for {ds}")
    return sorted(arms - {"full"})


def _majority(pred, k):
    # In 1-1-1 ties np.argmax uses the first (lowest indexed) class.
    return (np.asarray(pred)[:, :, None] == np.arange(k)).sum(0).argmax(1)


def _rps_changes(tasks, group, soft, primary):
    """Rebuild the identical union-calendar draws, independent of published CIs."""
    cfg = soft["config"]
    equal = cfg["aggregate"]
    control = sorted(set(soft["scores"][equal]) - {"full"})
    if not control:
        return {}
    calendar = {ds: _clock(t["dates"])[0] for ds, t in sorted(tasks.items())}
    union = np.unique(np.concatenate(list(calendar.values())))
    locs = {ds: np.searchsorted(union, ix) for ds, ix in calendar.items()}
    g = cfg["groups"][group]
    reps = cfg["reps"]
    rng = np.random.default_rng(g["seed"])
    w, dropped = _weights(len(union), g["block"], locs, reps, rng)
    digest = hashlib.sha256(w.astype("<i4").tobytes()).hexdigest()
    if digest != g["weights_sha256"] or dropped != g["rejected_empty"]:
        raise AssertionError("Bootstrap draw mismatch")
    changes = np.zeros((reps + 1, len(control)), dtype=np.float64)
    for ds, loc in locs.items():
        t = tasks[ds]
        truth = np.eye(t["n_classes"])[np.asarray(t["y"], dtype=int)]
        # RPS is mean threshold-wise squared error. Average the losses across
        # seeds per example before resampling the time axis for every method.
        def losses(arm):
            err = np.asarray(t["prob"][arm], dtype=np.float64) - truth
            return np.square(err[..., :-1].cumsum(-1)).mean(-1).mean(0)
        ref = losses("full")
        design = np.column_stack([ref - losses(a) for a in control])
        wt = np.ascontiguousarray(w[:, loc])
        changes += (wt @ design) / wt.sum(1, keepdims=True)
        del wt
    changes /= len(tasks)
    point, boot = changes[0], changes[1:]
    ci = np.quantile(boot, [.025, .975], axis=0)
    pval = (1 + (np.abs(boot - point) >= np.abs(point)).sum(0)) / (reps + 1)
    result = {}
    for col, arm in enumerate(control):
        target = soft["pairs"][equal]["full-" + arm]["rps"]
        np.testing.assert_allclose([point[col], *ci[:, col]], [target["mean"], *target["ci"]],
                                   atol=1e-12, rtol=1e-10)
        result[arm] = dict(rps_p=float(pval[col]), rps_holm=None)
    for arm, adj in _holm({arm: result[arm]["rps_p"] for arm in primary}).items():
        result[arm]["rps_holm"] = adj
    return result


def _changes(tasks, controls, votes, eq):
    out = {}
    for ds, t in tasks.items():
        out[ds] = {}
        for arm in controls:
            n = len(t["ids"])
            switches = np.not_equal(t["pred"]["full"], t["pred"][arm])
            majority = int((votes[ds]["full"] != votes[ds][arm]).sum())
            mae = None
            if arm in t["prob"]:
                p, q = (np.asarray(t["prob"][k], dtype=np.float64) for k in ("full", arm))
                mae = float(np.abs(p - q).mean())
            out[ds][arm] = dict(n=n, flip_majority=majority, flip_seeds=int(switches.sum()),
                                n_seeds=int(switches.size), prob_mae=mae,
                                **{f"flip_{s}": int(z.sum()) for s, z in zip(SEEDS, switches)})
    out[eq] = {}
    for arm in controls:
        seq = [out[ds][arm] for ds in tasks]
        item = {k: sum(v[k] for v in seq) for k in seq[0] if k != "prob_mae"}
        item["prob_mae"] = (float(np.mean([v["prob_mae"] for v in seq]))
                            if all(v["prob_mae"] is not None for v in seq) else None)
        out[eq][arm] = item
    return out


def _columns(values, delta):
    fields = {}
    for metric in (*HARD, *SOFT):
        item = values.get(metric, {})
        fields[metric] = item.get("mean")
        fields[metric + "_sd"] = item.get("std")
        if delta:
            fields[metric + "_lo"], fields[metric + "_hi"] = item.get("ci", (None, None))
        for seed, value in zip(SEEDS, item.get("seeds", (None,) * 3)):
            fields[f"{metric}_{seed}"] = value
    return fields


def _export(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(tasks, dest, group, block, primary):
    """Write six scores, full-minus-control paired tests and diagnostics.

    primary is a sequence of control names defining the Holm family for
    equal-task RPS. A missing probability on any task removes the control
    from the equal aggregate of proper scores, never from hard comparisons.
    """
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    primary = list(primary)
    controls = _check(tasks, group, primary)
    contrasts = [("full", arm) for arm in controls]
    votes = {ds: {a: _majority(v, t["n_classes"]) for a, v in t["pred"].items()}
             for ds, t in tasks.items()}
    with threadpool_limits(limits=1, user_api="blas"):
        hard = evaluate(tasks, contrasts, block, REPS, SEED, SEEDS, votes)
        soft = paired(tasks, contrasts, block, REPS, SEED)
        if hard["config"]["groups"] != soft["config"]["groups"]:
            raise AssertionError("Mismatched hard and probability draws")
        tests = _rps_changes(tasks, group, soft, primary)
    eq = hard["config"]["aggregate"]
    flips = _changes(tasks, controls, votes, eq)
    scores, pairs = [], []
    for ds, hard_scores in hard["scores"].items():
        n = flips[ds][controls[0]]["n"]
        for a, h in hard_scores.items():
            values = {**h, **soft["scores"][ds].get(a, {})}
            scores.append(dict(ds=ds, arm=a, n=n, **_columns(values, False)))
        for a, b in contrasts:
            key = a + "-" + b
            values = {**hard["pairs"][ds][key], **soft["pairs"][ds].get(key, {})}
            counts = hard["pairs"]["pooled" if ds == eq else ds][key]["mcnemar"]["primary"]
            if counts["corrected"] + counts["hurt"] > flips[ds][b]["flip_majority"]:
                raise AssertionError("Correctness switches cannot exceed decision switches")
            test = tests.get(b, {}) if ds == eq else {}
            pairs.append(dict(ds=ds, new=a, reference=b, **flips[ds][b], **counts,
                              rps_p=test.get("rps_p"), rps_holm=test.get("rps_holm"),
                              **_columns(values, True)))
    diagnostics = dict(group=group, aggregate=eq, training_seeds=SEEDS, primary=primary,
                       draw=hard["config"]["groups"][group], reps=REPS, bootstrap_seed=SEED,
                       contrast="full minus control, negative RPS favors full",
                       p="two-sided exact McNemar on majority votes, tie to lowest index, pooled counts on aggregate",
                       rps_p="two-sided centered paired time-block bootstrap, plus-one correction, equal-task RPS",
                       rps_holm="Holm on primary controls only, computed independently per group",
                       prob_mae="absolute probability difference averaged over classes, samples and seeds, then tasks",
                       counts="flip_majority/n and flip_seeds/n_seeds use pooled counts on the equal-task row",
                       tests=tests, changes=flips)
    dest.mkdir(parents=True)
    _export(dest / "scores.csv", scores)
    _export(dest / "pairs.csv", pairs)
    for name, result in [("categorical", hard), ("probability", soft), ("diagnostics", diagnostics)]:
        with (dest / (name + ".json")).open("x", encoding="utf-8") as f:
            json.dump(result, f, allow_nan=False, ensure_ascii=False, indent=2)
            f.write("\n")
    return diagnostics
