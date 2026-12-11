"""TimeCAP-A v1: dated case retrieval, decision-preserving fusion and lazy reader."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from ablation_stats import DATASETS, read, sha
from architecture_fusion import scores
from issued_analog import DEFAULT
from shared_context_analogs import K, fuse, retrieve

LOCK = DEFAULT / 'locked/protocol.json'
LOCK_HASH = 'ca605993737af1cbbbfbff66a2719d4f460aa6aef66ac44485b528908f0b7770'


def checked_batch(batch, task):
    ids = np.asarray(batch['ids'])
    windows = np.asarray(batch['windows'])
    if str(batch['task']) != task or ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError('Expected one task and unique sample IDs per batch')
    if windows.ndim != 3 or windows.shape[0] != len(ids) or windows.shape[1] < 8:
        raise ValueError('Invalid observation windows')
    origin, end = [np.asarray(batch[k], dtype='datetime64[ns]') for k in ('origin', 'window_end')]
    if origin.shape != ids.shape or end.shape != ids.shape or np.isnat(origin).any():
        raise ValueError('Invalid prediction calendar')
    # The caller supplies an encoder output for the same window. A late window
    # invalidates that output as well, so falling back to the encoder is unsafe.
    if np.isnat(end).any() or (end > origin).any():
        raise ValueError('An observation window extends past its prediction time')
    return origin


def dated_context(batch, origins, width):
    values = np.asarray(batch.get('context', np.full((len(origins), width), np.nan)), dtype=float)
    stamps = np.asarray(batch.get('issued', np.full(len(origins), 'NaT')), dtype='datetime64[ns]')
    if values.shape != (len(origins), width) or stamps.shape != origins.shape:
        raise ValueError('Context values and release times must align with the windows')
    return np.where((stamps < origins)[:, None], values, np.nan)


def case_evidence(task, bank, query):
    """Each query uses only cases whose outcomes are already available at its origin."""
    if task not in DATASETS:
        raise ValueError('Unknown TimeCAP task')
    bo = checked_batch(bank, task)
    qo = checked_batch(query, task)
    ready = np.asarray(bank['outcome_available'], dtype='datetime64[ns]')
    labels = np.asarray(bank['labels'])
    width = np.asarray(bank['context']).shape[1]
    if ready.shape != bo.shape or np.any(ready < bo):
        raise ValueError('Invalid historical outcome availability')
    if labels.shape != bo.shape or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('Expected one integer class per case')
    if np.intersect1d(bank['ids'], query['ids']).size:
        raise ValueError('Case and query IDs overlap')
    nc = 3 if task.startswith('finance') else 2
    if np.any((labels < 0) | (labels >= nc)):
        raise ValueError('Invalid case label')
    gx, gq = dated_context(bank, bo, width), dated_context(query, qo, width)
    raw, windows = np.asarray(bank['windows']), np.asarray(query['windows'])
    if raw.shape[1:] != windows.shape[1:]:
        raise ValueError('Case and query windows must use the same schema')
    circular = (4,) if task.startswith('weather') else ()
    # Group origins with identical available history. Preserve bank order for ties.
    known = np.sort(ready[~np.isnat(ready)])
    counts = np.searchsorted(known, qo, side='left')
    probability = np.full((len(qo), nc), np.nan)
    neighbors = np.full((len(qo), K), -1, dtype=int)
    for count in np.unique(counts):
        if count < K:
            continue
        i = np.flatnonzero(counts == count)
        j = np.flatnonzero(ready < qo[i[0]])
        p, r = retrieve(raw[j], gx[j], labels[j], windows[i], gq[i], nc, circular)
        probability[i] = p
        ok = (r >= 0).all(1)
        neighbors[i[ok]] = j[r[ok]]
    return probability, neighbors


def protected_mix(base, evidence):
    """Cap the case weight where a competing class would overtake the base winner."""
    leader = base.argmax(1)
    row = np.arange(len(base))
    valid = np.isfinite(evidence).all(1)
    cases = np.where(valid[:, None], evidence, base)
    margin = base[row, leader, None] - base
    advantage = cases - cases[row, leader, None]
    limit = np.ones_like(base)
    np.divide(margin, margin + advantage, out=limit, where=advantage > 0)
    weight = np.where(valid, np.minimum(.75, limit.min(1)), 0.)
    # Leave a small numerical margin at a binding boundary.
    weight = np.where(weight < .75, weight * (1 - 1e-10), weight)
    result = base + weight[:, None] * (cases - base)
    ties = result.argmax(1) != leader
    result[ties] = base[ties]
    weight[ties] = 0.
    return result, weight


def classify(task, encoder, evidence, reader):
    """reader(indices) is called only for unresolved rows and returns integer votes."""
    if task not in DATASETS or sha(LOCK) != LOCK_HASH:
        raise ValueError('Unknown task or unexpected weather decision protocol')
    encoder = np.asarray(encoder, dtype=float)
    nc = 3 if task.startswith('finance') else 2
    if encoder.shape != evidence.shape or encoder.ndim != 2 or encoder.shape[1] != nc:
        raise ValueError('Encoder and case class dimensions differ')
    if not np.isfinite(encoder).all() or np.any(encoder < 0) or not np.allclose(encoder.sum(1), 1, atol=.001):
        raise ValueError('Invalid encoder probabilities')
    cut = read(LOCK)['tasks'][task]['cuts'].get('joint')
    labels, distributions, weights = [], [], []
    valid = np.isfinite(evidence).all(1)
    for vote in range(nc):
        base = softmax(scores(encoder, vote, .05), axis=-1)
        if cut is None:
            p, w = protected_mix(base, evidence)
            label = p.argmax(1)
        else:
            p = fuse(base, evidence)
            w = np.where(valid, .75, 0.)
            label = np.where(valid, p[:, 1] >= cut, base.argmax(1))
        labels.append(label)
        distributions.append(p)
        weights.append(w)
    classes = np.stack(labels)
    lower, upper = np.min(distributions, axis=0), np.max(distributions, axis=0)
    wlo, whi = np.min(weights, axis=0), np.max(weights, axis=0)
    ambiguous = (classes != classes[0]).any(0)
    i = np.flatnonzero(ambiguous)
    result = classes[0].copy()
    if len(i):
        votes = np.asarray(reader(i))
        if votes.shape != i.shape or not np.issubdtype(votes.dtype, np.integer) or not np.isin(votes, np.arange(nc)).all():
            raise ValueError('Reader must supply one valid class for each unresolved row')
        result[i] = classes[votes, i]
        lower[i] = upper[i] = np.asarray(distributions)[votes, i]
        wlo[i] = whi[i] = np.asarray(weights)[votes, i]
    return dict(prediction=result, reader_needed=ambiguous, score_lower=lower, score_upper=upper,
                case_weight_lower=wlo, case_weight_upper=whi)


def predict(task, bank, query, reader):
    p, indices = case_evidence(task, bank, query)
    ids = np.asarray(bank['ids'], dtype=str)
    neighbors = np.full(indices.shape, '', dtype=ids.dtype)
    ok = indices >= 0
    neighbors[ok] = ids[indices[ok]]
    return dict(ids=query['ids'], case_probability=p, neighbors=neighbors,
                **classify(task, query['encoder'], p, reader))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=DATASETS)
    for name in ('bank', 'queries', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.bank, allow_pickle=False) as bank, np.load(args.queries, allow_pickle=False) as queries:
        output = predict(args.task, bank, queries, lambda i: queries['reader_votes'][i])
    with args.out.open('xb') as stream:
        np.savez_compressed(stream, **output)
