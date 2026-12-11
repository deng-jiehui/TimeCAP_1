"""Audit an observed pressure direction and its incremental next-day rain signal."""
import argparse
import csv
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[4]
RUNS = ROOT / 'experiments/time_series_multimodal_tta/runs_timecap_ttca'
SOURCE = RUNS / 'evidence_ablation_20261108_canonical_lr-3e4_bs-32_seed-2026'
READINGS = Path(__file__).with_name('pressure_text_readings.tsv')
CITIES = ('ny', 'sf', 'hs')
ARMS = {'text': (), 'text_tail': ('tail',), 'text_day': ('day',),
        'text_day_tail': ('day', 'tail')}
PAIRS = [('text', 'text_tail'), ('text_day', 'text_day_tail')]
DIRECTIONS = {-1: 'down', 0: 'flat', 1: 'up'}


def read_pickle(path):
    with path.open('rb') as file:
        return pickle.load(file)


def metrics(y, probability):
    pred = probability >= 0.5
    return dict(auroc=roc_auc_score(y, probability), macro_f1=f1_score(y, pred, average='macro'),
                kappa=cohen_kappa_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                log_loss=float(loss(y, probability).mean()))


def loss(y, p):
    return -np.log(np.where(y, p, 1-p).clip(1e-15, 1))


def bootstrap_f1(y, p, ix):
    pred = p[ix] >= .5
    gold = y[ix]
    tp = (pred & gold).sum(axis=1)
    tn = (~pred & ~gold).sum(axis=1)
    errors = ix.shape[1] - tp - tn
    return tp / np.maximum(2*tp + errors, 1) + tn / np.maximum(2*tn + errors, 1)


def interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def inspect_city(city, args, readings, sample_rng, block_indices):
    prefix = f'weather_{city}_'
    weather = ROOT / 'dataset/weather'
    raw = read_pickle(weather / f'time_series_{city}.pkl')
    rain = read_pickle(weather / f'rain_{city}.pkl')
    indices = read_pickle(weather / 'indices.pkl')
    pos = {key: i for i, key in enumerate(indices)}
    with np.load(args.source / f'weather_{city}.npz') as saved:
        calibration = saved['calibration']
        assert np.array_equal(calibration, np.arange(len(calibration)))
        train_ids = saved['train_ids']
        cal_ids = saved['val_ids'][calibration]
        ids = np.concatenate((train_ids, cal_ids))
        text = np.vstack((saved['train_summary'], saved['val_summary'][calibration]))
    rows = json.loads((args.source / f'weather_{city}_inputs.json').read_text())['rows']
    rows = {row['sample_id']: row for row in rows if row['split'] == 'train'}
    assert all(key.startswith(prefix) for key in ids)
    start = np.array([int(key[len(prefix):]) for key in ids])
    assert np.all(np.diff(start) == 24)
    # The weather summarizer sends raw column 1 as hPa. Legacy feature names differ.
    pressure = raw[start[:, None] + np.arange(24), 1]
    assert np.isfinite(pressure).all()
    delta = {'tail': pressure[:, -1] - pressure[:, -6], 'day': pressure[:, -1] - pressure[:, 0]}
    audit = []
    for i in np.sort(sample_rng.choice(len(train_ids), 20, replace=False)):
        key = ids[i]
        row = readings[key]
        audit.append(dict(**row, summary=rows[key]['summary'].strip(), last_six=pressure[i, -6:].tolist(),
                          observed=DIRECTIONS[np.sign(delta['tail'][i])], delta_hpa=delta['tail'][i]))
    assert {a['sample_id'] for a in audit} == {key for key in readings if key.startswith(prefix)}

    # Purge one training day so the last fit target precedes the first calibration window.
    fit = slice(0, len(train_ids)-1)
    cal = slice(len(train_ids), None)
    assert pos[start[fit][-1]] + 1 < pos[start[cal][0]]
    y = np.array([rain[pos[k]+1] for k in start], dtype=bool)
    probs = {}
    arm_metrics = {}
    for arm, variables in ARMS.items():
        # Two indicator columns per observation, with flat as reference.
        features = [text]
        for variable in variables:
            features.extend([(delta[variable] < 0)[:, None], (delta[variable] > 0)[:, None]])
        x = np.column_stack(features).astype(np.float64)
        model = LogisticRegression(C=args.C, solver='lbfgs', max_iter=1000, tol=1e-8, random_state=args.seed)
        model.fit(x[fit], y[fit])
        probs[arm] = model.predict_proba(x[cal])[:, 1]
        arm_metrics[arm] = metrics(y[cal], probs[arm])
    predictions = [dict(sample_id=key, rain=int(label), tail=DIRECTIONS[np.sign(diff)],
                        **{arm: float(p[i]) for arm, p in probs.items()})
                   for i, (key, label, diff) in enumerate(zip(cal_ids, y[cal], delta['tail'][cal]))]
    g = y[cal]
    paired = {}
    resamples = {}
    for base, plus in PAIRS:
        a, b = probs[base], probs[plus]
        gain = loss(g, a) - loss(g, b)
        fixed = int(((a >= .5) != g)[(b >= .5) == g].sum())
        broken = int(((b >= .5) != g)[(a >= .5) == g].sum())
        name = plus + '_vs_' + base
        reps = dict(log_loss_reduction=gain[block_indices].mean(axis=1),
                    macro_f1_delta=bootstrap_f1(g, b, block_indices)-bootstrap_f1(g, a, block_indices))
        resamples[name] = reps
        paired[name] = dict(log_loss_reduction=float(gain.mean()),
                            macro_f1_delta=arm_metrics[plus]['macro_f1']-arm_metrics[base]['macro_f1'],
                            auroc_delta=arm_metrics[plus]['auroc']-arm_metrics[base]['auroc'],
                            corrected=fixed, spoiled=broken,
                            mcnemar_p=binomtest(fixed, fixed+broken).pvalue if fixed+broken else 1.,
                            intervals={k: interval(v) for k, v in reps.items()})
    out = dict(n_fit=len(y[fit]), n_cal=len(g), n_rain_cal=int(g.sum()), metrics=arm_metrics, paired=paired)
    return out, predictions, audit, resamples, start[cal]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--C', type=float, default=10.)
    parser.add_argument('--seed', type=int, default=2026, help='Time-block resampling and solver seed')
    parser.add_argument('--block-days', type=int, default=7)
    parser.add_argument('--reps', type=int, default=5000)
    args = parser.parse_args()
    started = time.monotonic()
    with READINGS.open() as file:
        readings = {r['sample_id']: r for r in csv.DictReader(file, delimiter='\t')}
    with np.load(args.source / 'weather_ny.npz') as source:
        n = len(source['calibration'])
    rng = np.random.default_rng(args.seed)
    block = args.block_days
    if not 1 <= block <= n:
        raise ValueError('block-days must be between one and the calibration length')
    # Circular moving blocks, shared across cities observed on the same days.
    starts = rng.integers(n, size=(args.reps, (n + block - 1)//block))
    ix = ((starts[:, :, None] + np.arange(block)) % n).reshape(args.reps, -1)[:, :n]
    sample_rng = np.random.default_rng(2026)  # locked to the blind reading sheet
    results, boots, audits, predictions = {}, [], [], []
    reference_days = None
    with threadpool_limits(1):
        for city in CITIES:
            result, pred, audit, resamples, days = inspect_city(city, args, readings, sample_rng, ix)
            if reference_days is None:
                reference_days = days
            assert np.array_equal(days, reference_days)
            results[city] = result
            boots.append(resamples)
            audits.extend(audit)
            predictions.extend(pred)
    equal_city = {}
    for name in boots[0]:
        equal_city[name] = {}
        for key in ('auroc_delta', 'log_loss_reduction', 'macro_f1_delta'):
            item = dict(mean=float(np.mean([r['paired'][name][key] for r in results.values()])))
            if key in boots[0][name]:
                item['ci95'] = interval(np.mean([b[name][key] for b in boots], axis=0))
            equal_city[name][key] = item
    summary = dict(config={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                   source_readings_sha256=hashlib.sha256(READINGS.read_bytes()).hexdigest(),
                   code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   city=results, equal_city=equal_city, runtime_seconds=time.monotonic()-started)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in [('results', summary), ('text_audit', audits), ('calibration_predictions', predictions)]:
        (args.output / f'{name}.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
