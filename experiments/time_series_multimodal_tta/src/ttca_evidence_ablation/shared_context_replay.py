"""Replay previously used calibration rows to validate all seven input adapters."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ablation_stats import DATASETS, RUNS, SEEDS, read, sha, write
from all_sources_data import OUT as ARCHIVE, RAW, SOURCE, panels
from all_sources_mortality import snapshot
from all_sources_validate import data, external, timelines
from issued_analog import DEFAULT as WEATHER, backbone, heads, outlook
from shared_context_analogs import K, fuse, retrieve

OUT = RUNS / 'timecap_shared_context_k32_pool128_w075_cal_seed2026'


def context(ds, frame):
    if ds.startswith('weather'):
        source = WEATHER / 'issues' / (ds + '.csv')
        assert sha(source) == read(source.with_suffix('.json'))['sha256']
        return outlook(source, pd.DatetimeIndex(frame.origin))
    files = ['ili.json'] if ds.startswith('healthcare') else ['VIX9D.csv', 'VIX3M.csv']
    for name in files:
        assert sha(RAW / name) == read(RAW / (name + '.source.json'))['digest']
    return timelines(ds, frame)


def load_panel(ds):
    train, cal, _ = panels(ds)
    delay = 28 if ds.startswith('healthcare') else 1
    assert train.day.max() < cal.origin.min() - pd.Timedelta(days=delay)
    assert train.id.is_unique and cal.id.is_unique and set(train.id).isdisjoint(cal.id)
    cached = data(ds)
    idx = cal.zpos.to_numpy()
    np.testing.assert_array_equal(cached['ids'][idx], cal.id)
    base = backbone(cached['canonical'][:, idx].astype(float), cached['reader'][idx])
    with np.load(SOURCE / (ds + '.npz')) as archive:
        np.testing.assert_array_equal(archive['train_ids'][train.zpos], train.id)
        previous = archive['train_windows'][train.zpos].astype(float)
        if ds != 'healthcare_mortality':
            indices = archive['calibration'][idx]
            np.testing.assert_array_equal(archive['val_ids'][indices], cal.id)
            query = archive['val_windows'][indices].astype(float)
    if ds == 'healthcare_mortality':
        audit = read(ARCHIVE / 'mortality/asof.json')
        windows = []
        for row in cal.itertuples():
            values, source = snapshot(row.day)
            assert source == audit[row.id]
            windows.append(values)
        query = np.stack(windows)
    return train, cal, base, previous, query


def run(out):
    began = time.monotonic()
    out.mkdir(exist_ok=False, parents=True)
    lock = read(WEATHER / 'locked/protocol.json')
    checks = read(ARCHIVE / 'decision_lock.json')['rules']
    write(out/'protocol.json', dict(k=K, pool=4*K, blend=.75, seeds=SEEDS,
          stage='Historical calibration adapter replay only. Frozen dated training banks. Compare all-active candidate decisions and C=1 linear control at argmax. No select or test scoring, threshold fitting or policy changes.',
          code=sha(__file__), retrieval=sha(Path(__file__).with_name('shared_context_analogs.py')),
          calibration_skills={d:checks[d]['skill'] for d in DATASETS}))
    diagnostics = []
    records = []
    for ds in DATASETS:
        train, cal, base, old, new = load_panel(ds)
        g, q = context(ds, train), context(ds, cal)
        nc = base.shape[-1]
        circular = (4,) if ds.startswith('weather') else ()
        y = train.y.to_numpy()
        a, refs = retrieve(old, g, y, new, q, nc, circular)
        linear, _ = external(g, y, q, nc)
        ok = (refs >= 0).all(axis=1)
        if ds.startswith('weather'):
            reference = heads(old, g, y, new, q, q)['joint']
            np.testing.assert_allclose(reference, a[:, 1], atol=1e-12)
        for pred in (a, linear):
            dist = fuse(base, pred)
            np.testing.assert_allclose(dist.sum(-1), 1, atol=1e-6)
            missing = ~np.isfinite(pred).all(1)
            np.testing.assert_array_equal(dist[:,missing], base[:,missing])
        candidates = fuse(base, a).argmax(-1)
        controls = fuse(base, linear).argmax(-1)
        baseline = base.argmax(-1)
        for j, sid in enumerate(cal.id):
            neighbors = train.id.to_numpy()[refs[j]].tolist() if ok[j] else []
            for s, seed in enumerate((*SEEDS, 'ensemble')):
                records.append(dict(task=ds, id=sid, origin=str(cal.origin.iloc[j].date()), seed=seed,
                                    baseline=baseline[s,j], retrieval=candidates[s,j], linear=controls[s,j],
                                    neighbors=json.dumps(neighbors)))
        diagnostics.append(dict(task=ds, calibration=len(cal), valid_bank=int((np.isfinite(g).all(1)&np.isfinite(old).all((1,2))).sum()),
                                retrieved=int(ok.sum()), linear_available=int(np.isfinite(linear).all(1).sum()),
                                changed=int((baseline[-1]!=candidates[-1]).sum()), previous_policy=lock['tasks'][ds]['reason'] or 'weather enabled'))
    pd.DataFrame(records).to_csv(out/'decisions.csv', index=False)
    table = pd.DataFrame(diagnostics)
    table.to_csv(out/'coverage.csv', index=False)
    write(out/'audit.json', dict(seconds=time.monotonic()-began, predictions=sha(out/'decisions.csv'),
                                  n=sum(table.calibration), available=sum(map(int,table.retrieved))))
    print(table.to_string(index=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=OUT)
    with threadpool_limits(1):
        run(cli.parse_args().out)
