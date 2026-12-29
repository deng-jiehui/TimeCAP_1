"""Data contract. Only the adapter knows TimeCAP field and column names."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from common import QUESTIONS, SEEDS, cutoffs, seed, table, publish, receipt, sha, read, bundle
from paper_common import TASKS, SIZES, DEFAULT, H, digest
from paper_inputs import load as baseline
from density import Density, Rules
from preflight import majority, skill

HERE = Path(__file__).resolve().parent
assert tuple(s["file"] for s in QUESTIONS) == TASKS
CONFIG = Rules(budget=3)
N_TOTAL = 1782
assert sum(SIZES.values()) == N_TOTAL


@dataclass(frozen=True)
class Task:
    """Contract passed to the predictor. No benchmark, index, domain or file name."""

    question: str
    classes: tuple
    x: np.ndarray
    h: np.ndarray
    words: np.ndarray
    cuts: np.ndarray
    texts: np.ndarray
    target: np.ndarray
    y: np.ndarray
    names: tuple
    tools: tuple
    cutoff: np.ndarray

    @property
    def k(self):
        return len(self.classes)

    @property
    def m(self):
        return len(self.y)

    @property
    def n(self):
        return len(self.x)


def contract(t, stage, root):
    main = stage == "paper"
    if main:
        assert (root / "design.json").is_file()
    spec = QUESTIONS[TASKS.index(t)]
    # Archive validates target definitions against the training labels only.
    d = baseline(t, early=not main)
    assert len(d.y) == len(d.target) == d.m
    a, b = 3 * d.m // 5, 4 * d.m // 5
    left, right = dict(cal=(a, b), select=(b, d.m), paper=(d.c, d.n))[stage]
    if main:
        assert right - left == SIZES[t]
        assert d.c > d.m
    fit = d.m if main else a - 1  # embargo before the first calibration row
    assert fit < left
    issue = cutoffs(spec, d.dates[:right])
    assert (issue[1:] > issue[:-1]).all()
    # Definitions are frozen by the original benchmark. No label-driven coding.
    assert len(spec["classes"]) == d.k
    fields = {k: getattr(d, k)[:right] for k in ("x", "h", "words", "cuts", "texts")}
    task = Task(
        spec["question"],
        tuple(spec["classes"]),
        **fields,
        target=d.target[:fit],
        y=d.y[:fit],
        names=tuple(d.names),
        tools=tuple(v[:right] for v in d.tools),
        cutoff=issue,
    )
    ids = d.ids[left:right]
    dates = d.dates[left:right]
    query = np.arange(left, right)
    assert len(query) == len(ids) == len(set(ids)) and dates[0] > d.dates[fit - 1]
    # No select or paper label is exported by this adapter.
    truth = d.y[query] if stage == "cal" else None
    return task, SimpleNamespace(query=query, ids=ids, dates=dates, truth=truth)


def metric(y, p):
    k = p.shape[-1]
    f = f1_score(y, p.argmax(1), average="macro", labels=range(k), zero_division=0)
    score = roc_auc_score(np.eye(k)[y], p, average="macro") if len(np.unique(y)) == k else None
    return dict(f1=float(f), auroc=float(score) if score is not None else None)


def preflight(root):
    seed()
    start = monotonic()
    dest = root / "baseline"
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    detail = []
    sig = {}
    data = {}
    for t in TASKS:
        ti = monotonic()
        d, ref = contract(t, "cal", root)
        y = ref.truth
        pred = []
        for s in SEEDS:
            tick = monotonic()
            p = Density(d, d.m, s, CONFIG).posterior(ref.query)
            pred.append(p)
            detail.append(
                dict(
                    task=t, seed=s, **skill(y, p.argmax(1), d.k), **metric(y, p), seconds=monotonic() - tick
                )
            )
        p = np.stack(pred)
        row = dict(
            task=t,
            fit=d.m,
            first=ref.dates[0],
            last=ref.dates[-1],
            **skill(y, majority(p.argmax(2), d.k), d.k),
            f1=np.mean([metric(y, v)["f1"] for v in p]),
            auroc=np.mean([metric(y, v)["auroc"] for v in p]),
            seconds=monotonic() - ti,
        )
        rows.append(row)
        sig[t] = bundle(dest / f"{t}.npz", ids=ref.ids, dates=ref.dates, seeds=SEEDS, prob=p)
        data[t] = dict(
            ordered=digest(ref.ids),
            history=digest(d.x),
            text=digest(d.words),
            train=digest(d.y),
            fields=sha(DEFAULT / f"development/{t}.npz"),
            history_release=sha(H / "preflight.json"),
        )
        print(
            t,
            *(round(row[k], 5) for k in ("kappa", "balanced_accuracy", "p", "f1", "auroc")),
            row["role"],
            flush=True,
        )
    publish(
        root / "preflight.json",
        dict(
            tasks=table(root / "preflight.csv", rows),
            seeds=SEEDS,
            config=asdict(CONFIG),
            roles={r["task"]: r["role"] for r in rows},
            stage="inner calibration, 60/20/20, gap=1",
            per_seed=table(root / "preflight_seeds.csv", detail),
            predictions=sig,
            inputs=data,
            code=sha(Path(__file__)),
            perm_seed=2026,
            read_select_or_test_outcomes=False,
            **receipt(start),
        ),
    )


def qualified(root):
    r = read(root / "preflight.json")
    assert r["tasks"] == sha(root / "preflight.csv")
    return tuple(t for t, v in r["roles"].items() if v == "informative")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    preflight(**vars(ap.parse_args()))
