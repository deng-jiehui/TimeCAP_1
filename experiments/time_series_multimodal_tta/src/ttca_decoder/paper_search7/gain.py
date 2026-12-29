"""Exact one-step macro-F1 gains under a declared independent soft history.
The feedback state records only pre-event probabilities and issued classes.
"""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.stats import binomtest


def coefficients(prior, actions):
    """Return b, a so the action-specific gain for class j is b[j] + a[j]*p[j].

    For each class separately propagate P(C=c), E[T * 1(C=c)]. C counts actual
    positives and T true positives. There is no independence assumption between
    classes. Only different dates are independent in the counterfactual model.
    """
    n, k = prior.shape
    assert len(actions) == n and np.all((actions >= 0) & (actions < k))
    d = np.zeros((n + 1, k))
    d[0] = 1
    h = np.zeros_like(d)
    yes = np.eye(k)[actions]
    for i, p in enumerate(prior):
        prev = d[: i + 1] * p
        correct = (h[: i + 1] + d[: i + 1] * yes[i]) * p
        d[: i + 1] -= prev
        d[1 : i + 2] += prev
        h[: i + 1] *= 1 - p
        h[1 : i + 2] += correct
    denom = np.arange(n + 1)[:, None] + yes.sum(0)
    b = (-2 * h / (np.maximum(denom, 1) * (denom + 1))).sum(0)
    hit = (2 * (h + d) / (denom + 2) - 2 * h / (denom + 1)).sum(0)
    return b / k, (hit - b) / k


def convolution(prior, actions):
    """Equivalent generating function integral via exact-degree Gaussian quadrature."""
    n, k = prior.shape
    if n == 0:
        return np.zeros(k), np.ones(k) / k
    x, w = quadrature(n)
    flag = np.eye(k)[actions]
    base = 1 + (x[:, None, None] - 1) * prior[None]
    poly = base.prod(axis=1)
    tp = poly * np.sum(prior[None] * flag[None] / base, axis=1)
    xa = x[:, None] ** flag.sum(0)
    # h(x)=E(T*x^C)=x*tp, d(x)=E(x^C)=poly.
    b = (w[:, None] * (x[:, None] - 1) * xa * tp).sum(0)
    hit = (w[:, None] * x[:, None] * xa * (poly + (x[:, None] - 1) * tp)).sum(0)
    return 2 * b / k, 2 * (hit - b) / k


@lru_cache(maxsize=128)
def quadrature(n):
    # The maximum degree is 2*n+1. n+1 points integrate it exactly.
    x, w = np.polynomial.legendre.leggauss(n + 1)
    return (x + 1) / 2, w / 2


def corner(p, b, a, winner, lo, hi):
    """Smallest unnormalized advantage over any competitor after a bounded update.
    The normalizer is strictly positive. Every term is linear in its multiplier.
    """
    k = len(p)
    assert k >= 2 and 0 < lo <= 1 <= hi
    m = b[:, None] + np.diag(a)
    terms = (m[winner] - m) * p
    worst = np.where(terms < 0, hi, lo)
    gap = (terms * worst).sum(1)
    gap[winner] = np.inf
    return float(gap.min())


def transform(p, factor):
    v = p * factor
    return v / v.sum(-1, keepdims=True)


def policy(prior, actions, mode):
    if mode == "max":
        return np.zeros(prior.shape[1]), np.ones(prior.shape[1])
    if mode == "soft":
        t = np.eye(prior.shape[1])[actions]
        denom = (t + prior).sum(0)
        hit = (t * prior).sum(0)
        b = -2 * hit / (np.maximum(denom, 1e-10) * (denom + 1))
        good = 2 * ((hit + 1) / (denom + 2) - hit / (denom + 1))
        return b, good - b
    assert mode == "exact"
    return convolution(prior, actions)


@dataclass
class Decisions:
    pred: np.ndarray
    safe: np.ndarray
    gap: np.ndarray
    score: np.ndarray
    before: np.ndarray


def solve(warm, base, post, mode="exact", bound=2.0, memory=64):
    assert len(warm) > 0 and len(base) == len(post)
    assert bound >= 1 and memory >= 2
    n, k = base.shape
    p0 = np.vstack([warm[-(memory - 1) :], base])
    h = len(p0) - n
    actions = p0.argmax(1)
    gap = np.zeros(n)
    score = np.zeros((n, k))
    before = np.full(n, -1, int)
    for i in range(n):
        end = i + h
        idx = slice(max(0, end - memory + 1), end)
        b, a = policy(p0[idx], actions[idx], mode)
        before[i] = int(np.argmax(b + a * base[i]))
        gap[i] = corner(base[i], b, a, before[i], 1 / bound, bound)
        score[i] = b + a * post[i]
        actions[end] = int(score[i].argmax())
    safe = gap > 1e-10
    if not np.array_equal(before[safe], actions[h:][safe]):
        raise AssertionError("An update violated the certificate")
    return Decisions(actions[h:].copy(), safe, gap, score, before)


def paired(a, b):
    fixed = int((a & ~b).sum())
    lost = int((b & ~a).sum())
    p = binomtest(fixed, fixed + lost).pvalue if fixed + lost else 1.0
    return fixed, lost, float(p)
