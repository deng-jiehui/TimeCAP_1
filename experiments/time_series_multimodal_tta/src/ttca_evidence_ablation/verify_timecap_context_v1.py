"""Build runnable v1 input packs from archived calibration data and verify the release."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from ablation_stats import DATASETS, RUNS, SEEDS, metrics, read, sha, write
from all_sources_data import BASE, RAW, calendar, panels
from all_sources_validate import data
from architecture_fusion import scores
from issued_analog import A0_READER, FIXED, SOURCE, heads
from shared_context_replay import ARCHIVE, context, load_panel
from timecap_context_v1 import LOCK, case_evidence, classify, predict, protected_mix

OUT = RUNS / 'timecap_context_v1_k32_w075_seed2026'


def stamps(task, frame):
    origins = pd.DatetimeIndex(frame.origin)
    if task.startswith('weather'):
        return (origins - pd.Timedelta(hours=12)).to_numpy()
    if task.startswith('finance'):
        common = pd.concat([pd.read_csv(RAW/(s+'.csv'), parse_dates=['DATE']).set_index('DATE').CLOSE
                            for s in ('VIX9D', 'VIX3M')], axis=1).dropna().sort_index()
        days = common.index[common.min(axis=1) > 0]
        i = days.searchsorted(origins, side='left') - 1
        return np.where(i >= 0, days.to_numpy()[i], np.datetime64('NaT'))
    f = pd.DataFrame(read(RAW/'ili.json')['epidata']).dropna(subset=['release_date','wili'])
    f['release'] = pd.to_datetime(f.release_date)
    return np.asarray([f[f.release < day].sort_values('epiweek').drop_duplicates('epiweek').tail(4).release.max()
                       for day in origins], dtype='datetime64[ns]')


def pack(task, frame, windows):
    return dict(task=task, ids=frame.id.to_numpy(dtype=str), windows=windows, context=context(task,frame),
                origin=frame.origin.to_numpy(), issued=stamps(task,frame), window_end=frame.latest_input.to_numpy())


def inputs(task):
    if task.startswith('weather'):
        _, cal, _ = panels(task)
        with np.load(SOURCE/f'{task}.npz') as z, np.load(FIXED/task/'split.npz') as s, np.load(A0_READER/f'{task}_predictions.npz') as r:
            ids = z['val_ids']
            np.testing.assert_array_equal(ids, r['val_ids'])
            valid = s['calibration']; lookup = {ids[i]:i for i in valid}
            qpos = [lookup[i] for i in cal.id]
            tr = s['train']
            np.testing.assert_array_equal(z['train_ids'][tr], s['train_ids'])
            train = calendar(task, s['train_ids'])
            train['y'] = z['train_y'][tr]
            bank = pack(task, train, z['train_windows'][tr])
            query = pack(task, cal, z['val_windows'][qpos])
            ps, votes = z['base'][:,qpos].astype(float), r['R1'][qpos]
    else:
        train, cal, _, old, new = load_panel(task)
        stored = data(task)
        idx = cal.zpos.to_numpy()
        ps, votes = stored['canonical'][:,idx].astype(float), stored['reader'][idx]
        bank = pack(task, train, old)
        query = pack(task, cal, new)
        if task == 'healthcare_mortality':
            vintages = read(ARCHIVE/'mortality/asof.json')
            query['window_end'] = np.array([vintages[i]['data_end'] for i in cal.id], dtype='datetime64[ns]')
    # Conservative outcome availability for the archived bank. Clinical labels
    # are retrospective snapshots; the buffer is not a historical release stamp.
    delay = 28 if task.startswith('healthcare') else 1
    bank.update(labels=train.y.to_numpy(dtype=int), outcome_available=(train.day + pd.Timedelta(days=delay)).to_numpy())
    query.update(encoder=ps.mean(0), reader_votes=votes)
    return bank, query, ps, cal.y.to_numpy()


def verify(task, out):
    bank, query, ps, truth = inputs(task)
    dest = out / task
    dest.mkdir()
    for name, obj in [('bank', bank), ('queries', query)]:
        np.savez_compressed(dest/(name+'.npz'), **obj)
    case, refs = case_evidence(task, bank, query)
    votes = query['reader_votes']
    cut = read(LOCK)['tasks'][task]['cuts'].get('joint')
    if cut is not None:
        original = heads(bank['windows'],bank['context'],bank['labels'],query['windows'],query['context'],query['context'])['joint']
        np.testing.assert_allclose(case[:,1], original, atol=1e-12)
    rows = []
    for seed, enc in zip((*SEEDS, 'ensemble'), [*ps, ps.mean(0)]):
        n, nc = enc.shape
        choices = np.arange(nc)
        eager = []
        for v in choices:
            base = softmax(scores(enc,v,.05),axis=-1)
            if cut is None:
                eager.append(base.argmax(1))
            else:
                mixed = .25*base[:,1] + .75*original
                eager.append(np.where(np.isfinite(mixed), mixed >= cut, base.argmax(1)))
        expected = np.asarray(eager)[votes, np.arange(n)]
        expected_calls = (np.asarray(eager) != eager[0]).any(0)
        calls = []
        def reader(pos):
            calls.extend(pos)
            return votes[pos]
        result = classify(task, enc, case, reader)
        np.testing.assert_array_equal(expected, result['prediction'])
        np.testing.assert_array_equal(np.flatnonzero(expected_calls), np.asarray(calls, int))
        if seed == 'ensemble':
            with np.load(dest/'bank.npz') as b, np.load(dest/'queries.npz') as q:
                full = predict(task,b,q,lambda pos:q['reader_votes'][pos])
            np.testing.assert_array_equal(full['prediction'],expected)
            np.savez_compressed(dest/'predictions.npz', **full)
        base = softmax(scores(enc,votes,.05),axis=-1)
        if cut is None:
            observed, weight = protected_mix(base, case)
        else:
            weight = np.where(np.isfinite(original), .75, 0.)
            observed = np.where(weight[:,None]>0, .25*base+.75*case, base)
        assert (result['score_lower'] <= observed + 1e-13).all() and (result['score_upper'] >= observed - 1e-13).all()
        m = metrics(truth, expected, nc)
        row = dict(task=task, seed=seed, n=n, cases=int((refs>=0).all(1).sum()), reader_calls=len(calls),
                   changed_labels=int((expected!=result['prediction']).sum()), weighted_cases=int((weight>0).sum()),
                   score_changes=int((abs(observed-base).max(1)>1e-10).sum()),
                   **{k:m[k] for k in ('macro_f1','kappa','balanced_accuracy')})
        rows.append(row)
    return rows


def run(out):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    previous = read(ARCHIVE/'decision_lock.json')
    write(out/'protocol.json', dict(version='1.0', stage='archived calibration; engineering verification with all possible reader votes',
        seeds=SEEDS, k=32, candidate_pool=128, max_case_weight=.75, reader_weight=.05,
        historical_rules=sha(LOCK), preflight={d:previous['rules'][d]['skill'] for d in DATASETS},
        implementation=sha(Path(__file__).with_name('timecap_context_v1.py')), replay=sha(__file__)))
    rows = [r for task in DATASETS for r in verify(task,out)]
    frame = pd.DataFrame(rows)
    frame.to_csv(out/'verification.csv',index=False)
    print(frame[frame.seed=='ensemble'].to_string(index=False))
    write(out/'audit.json',dict(seconds=time.monotonic()-start, results=sha(out/'verification.csv'),
                                packs={d:{p.name:sha(p) for p in sorted((out/d).glob('*.npz'))} for d in DATASETS}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=OUT)
    with threadpool_limits(1):
        run(p.parse_args().out)
