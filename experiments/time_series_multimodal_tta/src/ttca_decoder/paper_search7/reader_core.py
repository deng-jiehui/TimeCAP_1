"""Counterfactual guidance from past tool reads. The task object has no dataset name."""

from dataclasses import replace
import numpy as np
from scipy.special import softmax
from cohort import CONFIG, SEEDS
from density import Density, loss


def normalized_distance(x, y):
    a = (x * x).sum(1)[:, None] + (y * y).sum(1) - 2 * (x @ y.T)
    return a.clip(0) / max(2 * y.var(0).sum(), 1e-7)


def groups(plans):
    blocks = {}
    for i, mask in enumerate(plans):
        assert len(set(mask)) == len(mask) <= 2
        blocks.setdefault(tuple(sorted(mask)), []).append(i)
    for mask, ids in blocks.items():
        yield mask, np.array(ids)


def without_history(d):
    # Keep only the units/thresholds needed to define the task.
    # Also remove the velocity and summary inputs in the external-only control.
    return replace(d, h=np.zeros_like(d.h), x=np.zeros_like(d.x), words=np.zeros_like(d.words))


class Reader:
    def __init__(self, d, external=False):
        self.d = d = without_history(d) if external else d
        self.rows = np.arange(3 * d.m // 5, d.m)
        self.earlier = int(self.rows[0] - 1)
        self.truth = np.eye(d.k)[d.y[self.rows]]
        self.models = [Density(d, d.m, s, CONFIG) for s in SEEDS]
        self.past = Density(d, self.earlier, None, CONFIG)
        self.live = Density(d, d.m, None, CONFIG)
        self.external = external
        self.refs = {}
        self.gains = {}
        self.rank = {}
        self.states = {}
        self.num = len(d.names)
        assert self.earlier >= 64 and np.all(self.rows < d.m)

    def earlier_p(self, mask):
        key = tuple(sorted(mask))
        if key not in self.refs:
            self.refs[key] = self.past.posterior(self.rows, key, not self.external)
        return self.refs[key]

    def warm(self):
        # No validation or endpoint labels. Warm-up scores also come from earlier training.
        return self.earlier_p(())[-CONFIG.history :]

    def gain(self, mask):
        key = tuple(sorted(mask))
        if key not in self.gains:
            before = loss(self.truth, self.earlier_p(key))
            out = []
            for j in range(self.num):
                delta = 0 * before if j in key else before - loss(self.truth, self.earlier_p(key + (j,)))
                out.append(delta)
            self.gains[key] = np.array(out).T
        return self.gains[key]

    def fixed(self, limit=2):
        chosen = ()
        for _ in range(limit):
            v = self.gain(chosen).mean(0)
            v[list(chosen)] = -np.inf
            chosen += (int(v.argmax()),)
        return chosen

    def state(self, rows, mask):
        mask = tuple(sorted(mask))
        # Query-side fields can be opened only after they were requested.
        a, b = self.live, self.past
        s1 = a.posterior(rows, mask, not self.external)
        s2 = self.earlier_p(mask)
        links = [
            (s1, s2),
            (a.history.open(rows), b.history.open(self.rows)),
            (a.velocity.open(rows), b.velocity.open(self.rows)),
        ]
        for j in mask:
            links.append((a.tools[j].open(rows), b.tools[j].open(self.rows)))
        # Use only within-fit, standardized coordinates for the distance.
        dist = sum(normalized_distance(x, y) for x, y in links)
        return softmax(-dist, axis=1)

    def quote(self, rows, plans):
        n = len(rows)
        p = np.zeros((n, self.d.k))
        avg = np.zeros((n, self.num))
        se = avg.copy()
        for mask, ix in groups(plans):
            p[ix] = self.live.posterior(rows[ix], mask, not self.external)
            ht = self.gain(mask)
            w = self.state(rows[ix], mask)
            avg[ix] = w @ ht
            w2 = w * w
            var = w2 @ (ht**2) - 2 * avg[ix] * (w2 @ ht) + avg[ix] ** 2 * w2.sum(1, keepdims=True)
            se[ix] = np.sqrt(var.clip(0) + 1e-14)
        return p, avg, se

    def predict(self, rows, plans, text=True):
        assert len(rows) == len(plans)
        p = np.stack([m.issue(rows, plans, text=text and not self.external) for m in self.models])
        assert np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-9)
        return p

    def all_tools(self, rows):
        return np.stack([m.posterior(rows, tuple(range(self.num)), not self.external) for m in self.models])

    def numeric(self, rows, observed, counts=None, price=0):
        plans = [() for _ in rows]
        for step in range(2):
            _, v, _ = self.quote(rows, plans)
            for i in range(len(rows)):
                if len(plans[i]) != step:
                    continue
                v[i, list(plans[i])] = -np.inf
                v[i, observed[rows[i]] <= 0] = -np.inf
                if not np.isfinite(v[i]).any():
                    continue
                j = int(v[i].argmax())
                if (counts is not None and counts[i] > step) or (counts is None and v[i, j] > price):
                    plans[i] += (j,)
        return plans
