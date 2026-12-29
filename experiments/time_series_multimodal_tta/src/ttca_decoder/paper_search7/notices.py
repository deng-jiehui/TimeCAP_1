"""Public records are always filtered by issue time before any text scoring."""

import json
from dataclasses import dataclass
from functools import lru_cache
from collections import defaultdict
import numpy as np
from common import read, sha
from catalog import words, DAY, bm25, Card


@dataclass(frozen=True)
class Record:
    uid: str
    ts: int
    issuer: str
    stream: str
    title: str
    body: str
    url: str
    sha256: str


class Bank:
    def __init__(self, root, docs=None):
        if docs is None:
            path = root / "notices.jsonl"
            receipt = read(root / "notices.json")
            assert sha(path) == receipt["sha256"]
            with path.open() as f:
                docs = [Record(**json.loads(line)) for line in f]
            assert len(docs) == receipt["n"]
        self.docs = tuple(docs)
        self.index = {v.uid: v for v in docs}
        self.ts = np.array([r.ts for r in docs], dtype=np.int64)
        assert len(self.index) == len(self.docs) and np.all(np.diff(self.ts) >= 0)
        issue = defaultdict(list)
        for x in docs:
            issue[x.issuer, x.stream].append(x)
        self.stream = issue

    @lru_cache(maxsize=8000)
    def search(self, query, days, cut):
        assert 1 <= days <= 30 and 0 < len(query) <= 210
        left, right = np.searchsorted(self.ts, [cut - days * DAY, cut], side="left")
        rows = self.docs[left:right]
        cards = [Card(v.uid, v.ts, v.issuer, v.stream, v.title) for v in rows]
        hits = bm25(query, cards, 4)
        assert all(cut - days * DAY <= a.ts < cut for a in hits)
        return tuple(h.id for h in hits)

    def require(self, uid, cut):
        r = self.index[uid]
        assert r.ts < int(cut)
        return r

    @lru_cache(maxsize=50000)
    def terms(self, uid):
        x = self.index[uid]
        return frozenset(words(x.title + " " + x.body))

    def series(self, uid, query, days, cut, earlier):
        """Retrospective replay of the chosen topic against the past source stream.
        No earlier example may include a later record, including within the same day.
        """
        assert 1 <= days <= 30 and np.max(earlier) < cut
        chosen = self.require(uid, cut)
        assert chosen.ts >= cut - days * DAY
        vocabulary = set(words(query))
        selected = vocabulary & self.terms(uid)
        assert selected
        weight = np.zeros(len(earlier))
        for doc in self.stream[chosen.issuer, chosen.stream]:
            if doc.ts >= earlier[-1]:
                break
            # Only a record visible in at least one requested historical window is inspected.
            i, j = np.searchsorted(earlier, [doc.ts, doc.ts + days * DAY], side="right")
            if i == j:
                continue
            matched = selected.intersection(self.terms(doc.uid))
            if not matched:
                continue
            strength = len(matched) / len(selected)
            weight[i:j] = np.maximum(
                weight[i:j], strength * np.exp(-(earlier[i:j] - doc.ts) / (days * DAY))
            )
        return weight, tuple(sorted(selected))

    def description(self, uid, cut):
        r = self.require(uid, cut)
        return f"{r.issuer}, {(cut - r.ts) / 3600:.1f} hours ago: {r.title[:156]}"


def factors(prior, truth, weight, similar, bound):
    """A signed residual contrast with matched non-event times. Bound is predeclared."""
    assert 1 <= bound and len(prior) == len(weight)
    assert np.all((weight >= 0) & (weight <= 1)) and np.isclose(similar.sum(), 1)
    # Recent matches vs the same state without that match, normalized by both effective masses.
    event = similar * weight
    absent = similar * (1 - weight)
    if min(event.sum(), absent.sum()) <= 1e-12:
        return np.zeros(prior.shape[1])
    diff = event / event.sum() - absent / absent.sum()
    numerator = diff @ (truth - prior)
    variance = (diff**2) @ (prior * (1 - prior))
    # A unit prior observation prevents tiny supports from receiving an unbounded z-score.
    denominator = np.sqrt(variance + np.max(np.abs(diff)) ** 2)
    score = numerator / np.maximum(denominator, 1.0e-12)
    return np.log(bound) * np.tanh(score)
