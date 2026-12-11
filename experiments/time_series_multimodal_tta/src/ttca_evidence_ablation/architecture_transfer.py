"""Check the same architecture interventions on archived Boston and Dallas forecasts."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from a0_final_score import draws, weights
from a0_final_train import SOURCE
from ablation_stats import RUNS, SEEDS, SRC, choose_block, metrics, read, sha, write
from architecture_fusion import ARMS, Fusion, HistoricalEvidence, scores
from harness import jsonl
from run_architecture_fusion import (METRICS, METHODS, READER_WEIGHT, REPS, SEED, calibrate, csv_file,
                                     output_predictions, paired_record, preflight)


ARCHIVE = RUNS / 'timecap_summary_range_k8_alpha05_boston_dallas_seed2026'
SITES = {'Boston': 'weather_ny', 'Dallas': 'weather_hs'}
CODE = Path(__file__)


def observed(dates, split):
    # Reuse the released labels and the exact definition of a rain day from the source archive.
    import sys
    sys.path[:0] = [str(SRC), str(SRC / 'fnspid')]
    from summary_range_external import observe

    return observe(pd.DatetimeIndex(dates), split).reindex(pd.DatetimeIndex(dates))


def archive_panel(root, city, split):
    dest = root / split
    with np.load(dest / f'{city}_raw.npz') as raw:
        dates, windows = raw['dates'], raw['x']
    ids = np.asarray([f'{city}/{day}' for day in dates.astype('datetime64[D]')])
    locations = ('baseline',) if split == 'cal' else ('live', 'audit')
    panel = {'dates': dates, 'windows': windows, 'ids': ids}
    for name, key in (('embeddings', 'vectors'), ('actual_scores', 'p')):
        indexed = {}
        for part in locations:
            with np.load(dest / part / f'{name}.npz') as bank:
                for i, value in zip(bank['ids'], bank[key]):
                    if i in indexed:
                        raise ValueError(f'Duplicate archived input: {i}')
                    indexed[i] = value
        panel[key] = np.stack([indexed[i] for i in ids])
    rows = [row for part in locations for row in jsonl(dest / part / 'ordinary_responses.jsonl')]
    cache = {row['sample_id']: row for row in rows}
    if len(rows) != len(cache) or set(r['returned_model'] for r in rows) != {read(root / 'protocol.json')['pin']}:
        raise ValueError('Ambiguous archive responses or inconsistent predictor version')
    panel['reader'] = np.asarray([cache[i]['prediction'] for i in ids])
    panel['p'] = panel['p'].transpose(1, 0, 2).astype(np.float64)
    if split == 'eval':
        with np.load(dest / f'{city}_eager.npz') as eager:
            for column in ('ids', 'reader'):
                np.testing.assert_array_equal(panel[column], eager[column])
            np.testing.assert_allclose(panel['p'], eager['actual'], atol=1e-7)
    return panel


def hours(dates):
    return np.asarray(dates).astype('datetime64[h]').astype(np.int64)


def fit(out, archive):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    from alert_pair_seven import original_dates

    old = read(archive / 'protocol.json')
    if (old['reader_temperature'], old['top_p'], old['reader_seed'], old['reader_max_tokens']) != (0, 1, SEED, 600):
        raise ValueError('Reader decoding protocol differs from the planned comparison')
    lock = dict(archive=str(archive.resolve()), archived_protocol=sha(archive / 'protocol.json'),
                scope='Archived transfer check on two cities outside the original TimeCAP tasks. No novel test claims.',
                selection='Same method grid and fallback as the seven-task experiment, fitted only on early target-city calibration.',
                train_source=str(SOURCE.resolve()), reader=dict(model=old['pin'], temperature=0, top_p=1, seed=SEED, max_tokens=600),
                reader_weight=READER_WEIGHT, neighbor_count=8, seed=SEED, training_seeds=SEEDS, tasks={},
                code=sha(CODE), fusion_code=sha(CODE.with_name('architecture_fusion.py')),
                calibration_code=sha(CODE.with_name('run_architecture_fusion.py')))
    for city, ds in SITES.items():
        cal = archive_panel(archive, city, 'cal')
        y = observed(cal['dates'], 'cal')[city].to_numpy(dtype=int)
        base = scores(cal['p'].mean(0), cal['reader'], READER_WEIGHT)
        checks, reason = preflight(ds, y, cal['p'].mean(0), cal['reader'], base)
        with np.load(SOURCE / f'{ds}.npz') as bank:
            train_days = original_dates(bank['train_ids'])
            pretrained_days = original_dates(bank['val_ids'])
            if hours(pretrained_days).max() + 24 >= hours(cal['dates']).min():
                raise ValueError('Baseline development period must end before transfer calibration')
            history = HistoricalEvidence(bank['train_windows'], bank['train_summary'], hours(train_days),
                                         bank['train_y'], 2, circular=(4,), k=8, seed=SEED)
        profiles = {arm: Fusion() for arm in (*METHODS, 'shuffled_summary')}
        grid = {}
        if reason is None:
            evidence = history.retrieve(cal['windows'], cal['vectors'], hours(cal['dates']))
            for arm in METHODS:
                profiles[arm], grid[arm] = calibrate(arm, y, base, evidence, 2)
            profiles['shuffled_summary'] = Fusion('shuffled_summary', profiles['dual_structure'].strength)
        task = dict(eligible=reason is None, excluded=reason, preflight=checks, grid=grid, train=len(train_days),
                    cal=len(y), block=choose_block(y, base.argmax(-1)),
                    profiles={arm: vars(profile) for arm, profile in profiles.items()})
        rule = out / f'{city}_policy.json'
        write(rule, task)
        ev = archive_panel(archive, city, 'eval')
        if hours(cal['dates']).max() + 24 >= hours(ev['dates']).min():
            raise ValueError('Transfer calibration and evaluation must be separated in time')
        evidence = None if reason else history.retrieve(ev['windows'], ev['vectors'], hours(ev['dates']), controls=True)
        preds = output_predictions(ev['p'], ev['reader'], evidence, profiles)
        path = out / f'{city}_predictions.npz'
        np.savez_compressed(path, dates=ev['dates'], ids=ev['ids'], **preds)
        lock['tasks'][city] = dict(policy=sha(rule), prediction=sha(path), n=len(ev['ids']), block=task['block'])
        print(city, reason or task['profiles']['dynamic'], flush=True)
    write(out / 'lock.json', dict(**lock, seconds=time.monotonic() - start))


def score(out):
    start = time.monotonic()
    lock = read(out / 'lock.json')
    checks = {'code': CODE, 'fusion_code': CODE.with_name('architecture_fusion.py'),
              'calibration_code': CODE.with_name('run_architecture_fusion.py')}
    if any(lock[key] != sha(path) for key, path in checks.items()):
        raise ValueError('The frozen experiment code has changed')
    dst = out / 'evaluation'
    dst.mkdir(exist_ok=False)
    block = max(task['block'] for task in lock['tasks'].values())
    shared_dates, rows, paired, values = None, [], {}, {}
    for city, task in lock['tasks'].items():
        path = out / f'{city}_predictions.npz'
        if sha(path) != task['prediction'] or sha(out / f'{city}_policy.json') != task['policy']:
            raise ValueError(f'Modified transfer decision for {city}')
        with np.load(path) as z:
            dates = z['dates']
            if shared_dates is None:
                shared_dates = dates
                w = weights(len(dates), block, np.random.default_rng(SEED), REPS)
                truth = observed(dates, 'eval')
            np.testing.assert_array_equal(dates, shared_dates)
            y = truth[city].to_numpy(dtype=int)
            base = z['baseline'][-1]
            ref = draws(y, base, 2, w)
            paired[city] = {}
            for arm in ARMS:
                p = z[arm][-1]
                for seed, pred in zip((*SEEDS, 'ensemble'), z[arm]):
                    m = metrics(y, pred, 2)
                    rows.append(dict(city=city, seed=seed, method=arm, n=len(y), **{k: m[k] for k in METRICS}))
                draw = draws(y, p, 2, w)
                change = {k: draw[k] - ref[k] for k in METRICS}
                good = int(((p == y) & (base != y)).sum())
                bad = int(((p != y) & (base == y)).sum())
                paired[city][arm] = paired_record(change, good, bad)
                values.setdefault(arm, []).append((change, good, bad))
    equal = {arm: paired_record({k: np.mean([r[0][k] for r in group], axis=0) for k in METRICS},
                                sum(r[1] for r in group), sum(r[2] for r in group)) for arm, group in values.items()}
    csv_file(dst / 'metrics.csv', rows)
    write(dst / 'paired.json', dict(cities=paired, equal=equal, block=block, reps=REPS, seconds=time.monotonic() - start))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('lock', 'score'), required=True)
    p.add_argument('--archive', type=Path, default=ARCHIVE)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == 'lock':
            fit(args.output, args.archive)
        else:
            score(args.output)
