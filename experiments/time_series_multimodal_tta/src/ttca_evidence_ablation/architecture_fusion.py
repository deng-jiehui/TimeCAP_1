"""Observation-based evidence and train-only retrieval for TimeCAP's fixed predictor."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

VIEWS = ('shape', 'structure', 'summary', 'dual_shape', 'dual_structure', 'shuffled_summary')
ARMS = ('a0', 'baseline', *VIEWS[:-1], 'dynamic', 'shuffled_summary')


def channels(windows, circular=()):
    """Keep the physical geometry of angular channels across the zero-degree boundary."""
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] < 8 or not np.isfinite(x).all():
        raise ValueError('Expected finite sample-by-time-by-channel windows of length at least eight')
    if not circular:
        return x
    angles = np.deg2rad(x[:, :, circular])
    return np.concatenate((np.delete(x, circular, axis=2), np.sin(angles), np.cos(angles)), axis=2)


def structure(x):
    """Observed level, shift, variability, and the signed timing of recent extremes."""
    parts = np.stack([part.mean(1) for part in np.array_split(x, 4, axis=1)], axis=1)
    recent = x[:, -(x.shape[1] // 4):]
    event = (x - parts[:, :1])
    peak = np.abs(event).argmax(axis=1)[:, None, :]
    change = np.take_along_axis(event, peak, axis=1)[:, 0]
    age = (x.shape[1] - 1 - peak[:, 0]) / (x.shape[1] - 1)
    return (parts[:, -1],
            np.diff(parts, axis=1).reshape(len(x), -1),
            np.column_stack((x.std(1), recent.std(1))),
            change, change * age)


def shape(x):
    scale = x.std(axis=1, keepdims=True)
    return ((x - x.mean(axis=1, keepdims=True)) / np.where(scale > 1e-9, scale, 1)).reshape(len(x), -1)


def structure_distance(query, history):
    distances = []
    for q, t in zip(structure(query), structure(history)):
        center = np.median(t, axis=0)
        scale = np.subtract(*np.percentile(t, [75, 25], axis=0))
        scale = np.where(scale > 1e-9, scale, np.maximum(t.std(0), 1e-9))
        train = np.clip((t - center) / scale, -6, 6)
        target = np.clip((q - center) / scale, -6, 6)
        distances.append(cdist(target, train, metric='sqeuclidean') / t.shape[1])
    return np.mean(distances, axis=0)


def unit(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all() or (norm == 0).any():
        raise ValueError('Expected nonzero finite summary embeddings')
    return x / norm


def ranks(distance):
    order = np.argsort(distance, axis=1, kind='stable')
    return np.argsort(order, axis=1, kind='stable')


def reciprocal(rank, depth):
    return 1. / (depth + rank)


@dataclass
class Evidence:
    cases: dict
    votes: dict
    residuals: dict
    agreement: np.ndarray


class HistoricalEvidence:
    """References must be labeled historical observations with outcomes already available."""

    def __init__(self, windows, summaries, positions, labels, classes, *, circular=(), k=8, seed=2026):
        self.windows = channels(windows, circular)
        self.summaries = unit(summaries)
        self.positions = np.asarray(positions)
        self.labels = np.asarray(labels)
        self.classes = classes
        self.k = k
        self.circular = circular
        self.permutation = np.random.default_rng(seed).permutation(len(labels))
        if not (len(windows) == len(summaries) == len(positions) == len(labels)):
            raise ValueError('Expected one aligned vector, availability position and outcome per case')
        if not 1 <= k <= len(labels) or classes < 2 or np.any(np.diff(self.positions) <= 0) or not np.isin(self.labels, np.arange(classes)).all():
            raise ValueError('Expected strictly ordered positions and valid reference labels')
        self.prior = (np.bincount(self.labels, minlength=classes) + 1) / (len(labels) + classes)

    def retrieve(self, windows, summaries, query_positions, *, controls=False):
        q = channels(windows, self.circular)
        if q.shape[1:] != self.windows.shape[1:] or len(q) != len(summaries) or len(q) != len(query_positions):
            raise ValueError('Expected aligned queries using the historical window schema')
        horizon = self.windows.shape[1]
        # Force the entire frozen bank to be available before every query. Positions use the
        # window's underlying observation index, and this bound also excludes overlap.
        if self.positions[-1] + horizon >= min(query_positions):
            raise ValueError('The history bank must end before query windows and their embargo')
        temporal = ranks(cdist(shape(q), shape(self.windows), metric='sqeuclidean'))
        structured = ranks(structure_distance(q, self.windows))
        semantic = ranks(-(unit(summaries) @ self.summaries.T))
        u, v, s = (reciprocal(view, self.k) for view in (temporal, structured, semantic))
        scores = dict(shape=u, structure=v, summary=s, dual_shape=(u + s) / 2,
                      dual_structure=(u + v + 2 * s) / 4)
        if controls:
            scores['shuffled_summary'] = (u + v + 2 * s[:, self.permutation]) / 4
        cases = {view: self._select(score, horizon) for view, score in scores.items()}
        votes = {view: np.eye(self.classes)[self.labels[idx]].mean(axis=1) for view, idx in cases.items()}
        residuals = {view: np.log((self.k * vote + self.prior) / ((self.k + 1) * self.prior))
                     for view, vote in votes.items()}
        # Give weight only to outcomes supported by the independent numerical and text views.
        # A tied view contributes zero confidence, including when the tie-break selects the same class.
        numeric = np.eye(self.classes)[self.labels[self._select((u + v) / 2, horizon)]].mean(axis=1)
        text = votes['summary']
        agreed = (numeric.argmax(1) == text.argmax(1)) & (numeric.argmax(1) == votes['dual_structure'].argmax(1))
        agreement = np.where(agreed, np.minimum(margin(numeric), margin(text)), 0.)
        return Evidence(cases, votes, residuals, agreement)

    def _select(self, scores, horizon):
        result = []
        for order in np.argsort(-scores, axis=1, kind='stable'):
            selected = []
            for index in order:
                if all(abs(self.positions[index] - self.positions[prev]) > horizon for prev in selected):
                    selected.append(index)
                    if len(selected) == self.k:
                        break
            if len(selected) < self.k:
                raise ValueError('Insufficient nonoverlapping historical cases')
            result.append(selected)
        return np.asarray(result, dtype=int)


def margin(scores):
    pair = np.sort(scores, axis=-1)[..., -2:]
    return pair[..., 1] - pair[..., 0]


def log_prob(probabilities):
    return np.log(np.maximum(np.asarray(probabilities, dtype=np.float64), np.finfo(float).tiny))


def scores(probabilities, vote, reader_weight):
    z = log_prob(probabilities)
    return (1 - reader_weight) * z + reader_weight * np.eye(z.shape[-1])[vote]


@dataclass(frozen=True)
class Fusion:
    view: str = 'baseline'
    strength: float = 0.
    support: float = 0.
    baseline_margin: float = 0.

    def correct(self, baseline, evidence):
        if self.strength == 0:
            return baseline
        if self.view == 'dynamic':
            # Measure uncertainty before adding any retrieval evidence.
            active = (evidence.agreement > self.support) & (margin(baseline) <= self.baseline_margin)
            weight = self.strength * evidence.agreement * active
            residual = evidence.residuals['dual_structure']
            winner = np.eye(residual.shape[-1], dtype=bool)[evidence.votes['dual_structure'].argmax(-1)]
            favored = np.where(winner, residual, 0).sum(-1)
            rivals = np.where(winner, -np.inf, residual).max(-1)
            # The prior adjustment can veto the shared label, but cannot endorse its rival.
            return baseline + (weight * np.maximum(favored - rivals, 0))[..., None] * winner
        return baseline + self.strength * evidence.residuals[self.view]

    def predict(self, probabilities, reader_weight, read, evidence=None):
        """Single-query entry point. Read the predictor only if it can change the returned class."""
        z = log_prob(probabilities)
        candidates = []
        for vote in range(len(z)):
            baseline = (1 - reader_weight) * z + reader_weight * np.eye(len(z))[vote]
            candidates.append(int(self.correct(baseline, evidence).argmax(axis=-1).item()))
        if len(set(candidates)) == 1:
            return candidates[0]
        vote = read()
        if not 0 <= vote < len(z):
            raise ValueError('Unknown reader outcome')
        return candidates[vote]
