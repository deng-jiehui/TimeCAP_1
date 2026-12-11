"""Shared issue-conditioned retrieval for binary and multiclass TimeCAP tasks."""
import numpy as np

from architecture_fusion import channels
from issued_analog import K, distance


def window_features(windows, circular):
    values = channels(windows, circular)
    parts = [np.quantile(part, [.25, .5, .75], axis=1).transpose(1, 0, 2)
             for part in np.array_split(values, 4, axis=1)]
    return np.concatenate(parts, axis=1).reshape(len(values), -1)


def retrieve(train_windows, train_context, labels, windows, context, n_classes, circular=()):
    """Return smoothed probabilities and positions in the supplied historical bank."""
    labels = np.asarray(labels)
    past = np.isfinite(train_context).all(1) & np.isfinite(train_windows).all((1, 2))
    rows = np.flatnonzero(past)
    current = np.isfinite(context).all(1) & np.isfinite(windows).all((1, 2))
    probs = np.full((len(context), n_classes), np.nan)
    neighbors = np.full((len(context), K), -1, dtype=int)
    if not np.isin(labels, np.arange(n_classes)).all():
        raise ValueError('Historical labels outside configured class range')
    if len(rows) < K or np.unique(labels[rows]).size < 2 or not current.any():
        return probs, neighbors
    context_distance = distance(train_context[past], context[current])
    pool = np.argsort(context_distance, axis=1, kind='stable')[:, :4*K]
    shape_distance = distance(window_features(train_windows[past], circular),
                              window_features(windows[current], circular))
    ranking = np.argsort(np.take_along_axis(shape_distance, pool, axis=1), axis=1, kind='stable')
    chosen = rows[np.take_along_axis(pool, ranking[:, :K], axis=1)]
    neighbors[current] = chosen
    counts = np.eye(n_classes)[labels[chosen]].sum(axis=1)
    probs[current] = (counts + 1) / (K + n_classes)
    return probs, neighbors


def fuse(baseline, context_probability):
    """Use the baseline distribution for rows without a valid context prediction."""
    usable = np.isfinite(context_probability).all(axis=-1, keepdims=True)
    return np.where(usable, .25 * baseline + .75 * context_probability, baseline)
