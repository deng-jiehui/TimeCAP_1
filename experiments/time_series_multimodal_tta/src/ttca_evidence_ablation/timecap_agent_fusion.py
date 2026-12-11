"""Train and serve a dated evidence readout alongside the released TimeCAP head."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cross_city_event_train import encode
from timecap_context_v1 import checked_batch, predict
from timecap_evidence_agent import query_context

HEADS = ('forecast', 'conditional')


def design(name, context, windows, origins):
    if name == 'forecast':
        return context
    if name != 'conditional':
        raise ValueError('Unknown evidence readout')
    # The forecast covers all precipitation. Recent temperature and humidity help
    # distinguish a local rain event from a cold or lightly precipitating day.
    recent = windows[:, -6:, :].mean(1)
    wet = context[:, 8]
    interactions = recent[:, [0, 2]] * wet[:, None]
    return np.column_stack([context, encode(windows, origins), interactions])


def fit_head(name, context, windows, origins, y, seed):
    x = design(name, context, windows, origins)
    ok = np.isfinite(x).all(1)
    scale = StandardScaler().fit(x[ok])
    clf = LogisticRegression(C=.1, solver='liblinear', random_state=seed, max_iter=1000)
    clf.fit(scale.transform(x[ok]), y[ok])
    return dict(mean=scale.mean_.tolist(), scale=scale.scale_.tolist(),
                coef=clf.coef_[0].tolist(), bias=float(clf.intercept_[0]), n=int(ok.sum()))


def probability(name, model, context, windows, origins):
    from scipy.special import expit
    x = design(name, context, windows, origins)
    return expit(((x-model['mean'])/model['scale']) @ model['coef'] + model['bias'])


def decisions(score, encoder, weight, cut, fallback):
    combined = weight * score + (1-weight) * encoder
    return np.where(np.isfinite(combined), combined >= cut, fallback).astype(int)


def serve(task, bank, query, reader, sources, policy):
    """Use frozen parameters for a single task, with the released head as fallback."""
    import pandas as pd
    origin = pd.DatetimeIndex(checked_batch(query, task))
    context, issued, audit = query_context(task, origin, sources)
    enriched = dict(query, context=context, issued=issued)
    rule = policy['chosen']
    if rule['name'] == 'v1':
        result = predict(task, bank, enriched, reader)
        return dict(ids=query['ids'], prediction=result['prediction'], issued=issued, audit=audit)
    p = np.mean([probability(rule['name'], m, context, query['windows'], origin)
                 for m in policy['models'][rule['name']]],axis=0)
    valid = np.isfinite(p)
    fallback = np.zeros(len(p),int)
    if not valid.all():
        ix = np.flatnonzero(~valid)
        subset = {k:(v if k=='task' else np.asarray(v)[ix]) for k,v in enriched.items()}
        fallback[ix] = predict(task, bank, subset, lambda j:reader(ix[j]))['prediction']
    pred = decisions(p, np.asarray(query['encoder'])[:,1], rule['weight'], rule['cut'], fallback)
    return dict(ids=query['ids'], prediction=pred, issued=issued, audit=audit)
