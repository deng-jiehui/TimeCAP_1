"""One frozen tabular in-context learner. Only the support examples change."""
from functools import lru_cache
import numpy as np
from sklearn.utils.extmath import randomized_svd
from common import CK, N_ESTIMATORS, SEEDS, sha
from fetch_weights import CHECKSUM


def summaries(vectors, m, width=16):
    """Support-only PCA coordinates. Never refit with live or future query vectors."""
    v = np.array(vectors, dtype='float64')
    center = v[:m].mean(0)
    v -= center
    _, _, basis = randomized_svd(v[:m], min(width, m, v.shape[1]), random_state=2026, n_iter=4)
    return v @ basis.T


def series(x):
    diff = np.diff(x, axis=1)
    last = x[:, -1]
    scale = np.maximum(1.e-8, np.abs(x[:, :-1]))
    return np.hstack([last, x.mean(1), x.std(1), x.min(1), x.max(1),
                      x[:, -4:].mean(1), diff[:, -1], diff[:, -4:].mean(1), diff.std(1),
                      diff[:, -1] / scale[:, -1], np.sqrt(np.mean((diff / scale)**2, axis=1))])


def history(d):
    return np.column_stack((series(d.x), summaries(d.vectors, d.m))).astype('float32')


@lru_cache(maxsize=1)
def verify():
    assert sha(CK) == CHECKSUM


def context(x, train_y, seed, device):
    from tabicl import TabICLClassifier
    verify()
    assert seed in SEEDS and len(train_y) == len(x)
    clf = TabICLClassifier(n_estimators=N_ESTIMATORS, n_jobs=1, use_fa3=False,
                           device=device, model_path=str(CK), allow_auto_download=False,
                           kv_cache=True, use_amp=False, random_state=seed, batch_size=2)
    clf.fit(x, train_y)
    assert np.array_equal(clf.classes_, np.arange(len(clf.classes_)))
    return clf


def predict(features, labels, device, check=False):
    """Cached contexts contain support rows only. Queries cannot attend to each other."""
    x = np.asarray(features, dtype='float32')
    m = len(labels)
    assert len(x) > m and np.isfinite(x).all()
    result = []
    for seed in SEEDS:
        clf = context(x[:m], labels, seed, device)
        p = clf.predict_proba(x[m:]).astype(float)
        if check:
            one = clf.predict_proba(x[m:m+1])
            np.testing.assert_allclose(p[:1], one, atol=2.e-5, rtol=2.e-5)
        del clf
        assert np.all(p >= 0) and np.isfinite(p).all()
        result.append(p / p.sum(1, keepdims=True))
    return np.array(result)
