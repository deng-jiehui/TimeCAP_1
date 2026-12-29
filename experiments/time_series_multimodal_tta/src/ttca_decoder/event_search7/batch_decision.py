"""Exact same macro-F1 decision as the original, amortized over evidence ablations.

For one date the entering history of *probabilities* is common to all
ablations. Let J be how often class c was output in that history. For a
fixed J the two gain coefficients are affine in the indicator vector of
previous predictions. Tabulate at the same Gauss nodes as gain.convolution.
This optimization neither reads labels nor couples the decisions of two arms.
"""

import numpy as np
from numba import njit
from gain import quadrature, solve


@njit
def apply(intercept, beta, states, post, h):
    m, days, k = post.shape
    for t in range(days):
        for j in range(m):
            count = np.zeros(k, np.int32)
            for i in range(h):
                if states[j, t + i] >= 0:
                    count[states[j, t + i]] += 1
            a = np.zeros(k)
            b = np.zeros(k)
            for i in range(h):
                c = states[j, t + i]
                if c < 0:
                    continue
                n = count[c]
                v = beta[t, c, n, i]
                b[c] += v
                a[c] += beta[t, c, n + 1, i] - v
            win = -1e30
            choice = 0
            for c in range(k):
                s = b[c] + (intercept[t, c, count[c]] + a[c]) * post[j, t, c]
                if s > win:
                    win = s
                    choice = c
            states[j, t + h] = choice
    return states[:, h:].copy()


def kernel(warm, pre, window=64):
    h = window - 1
    assert len(warm) > 0 and h > 0
    empty = np.zeros((max(h - len(warm), 0), pre.shape[-1]))
    base = np.concatenate([empty, warm[-h:], pre])
    size, k = pre.shape
    x, w = quadrature(h)
    powers = x[None, :] ** np.arange(h + 2)[:, None] * (2 * w[None, :] / k)
    f = np.empty((size, k, h + 2), np.float64)
    b = np.empty((size, k, h + 2, h), np.float64)
    for j in range(size):
        q = base[j : j + h].T
        denominator = 1 + (x[None, :, None] - 1) * q[:, None, :]
        mass = denominator.prod(axis=2)
        f[j] = (mass * x[None, :]) @ powers.T
        v = mass[:, :, None] * (x[None, :, None] - 1) * q[:, None, :] / denominator
        b[j] = powers @ v
    return np.ascontiguousarray(f), np.ascontiguousarray(b)


class Engine:
    def __init__(self, warm, prior):
        self.prior = prior
        self.warm = warm
        self.h = 63
        self.mx = [kernel(warm, x, self.h + 1) for x in prior]

    def decide(self, post):
        assert post.ndim == 4 and post.shape[1:] == self.prior.shape
        assert np.isfinite(post).all() and post.min() >= 0
        np.testing.assert_allclose(post.sum(axis=-1), 1, atol=1e-10, rtol=0)
        d = []
        for j, (f, b) in enumerate(self.mx):
            states = np.zeros((len(post), self.h + post.shape[2]), dtype=np.int64)
            n = min(len(self.warm), self.h)
            states[:, : self.h - n] = -1
            states[:, self.h - n : self.h] = self.warm[-n:].argmax(-1)
            d.append(apply(f, b, states, np.ascontiguousarray(post[:, j], dtype=np.float64), self.h))
        return np.stack(d, axis=1)

    def validate(self, post, pred):
        assert post.shape == self.prior.shape and pred.shape == post.shape[:-1]
        for b, p, y in zip(self.prior, post, pred, strict=True):
            old = solve(self.warm, b, p, bound=1.0e12)
            np.testing.assert_array_equal(y, old.pred)


def check():
    rng = np.random.default_rng(2026)
    for k, start in ((2, 64), (3, 64), (2, 51), (3, 7)):
        warm = rng.dirichlet(np.ones(k), size=start)
        base = rng.dirichlet(np.ones(k), size=(3, 120))
        post = rng.dirichlet(np.ones(k), size=(4, 3, 120))
        post[0] = base
        engine = Engine(warm, base)
        pred = engine.decide(post)
        for x, y in zip(post, pred, strict=True):
            engine.validate(x, y)
        np.testing.assert_array_equal(engine.decide(post[::-1])[::-1], pred)
        print(k, "agree", pred.size)


if __name__ == "__main__":
    check()
