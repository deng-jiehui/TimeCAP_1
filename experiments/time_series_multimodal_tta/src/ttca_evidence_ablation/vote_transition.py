"""Decode archived LLM class labels using the direction of each A0 class probability."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ablation_stats import DATASETS, RUNS, SEEDS, metrics, read, sha, write
from a0_final_score import contrast, draws, fusion, weights
from a0_final_train import SOURCE

OUT = RUNS / 'timecap_vote_transition_eb8_temp1_seed2026'
PARENT = RUNS / 'timecap_a0_final_vs_timecap_d64_lr-3e4_bs-32_ep-12_seed2026'
METRICS = ('macro_f1', 'kappa', 'balanced_accuracy')
ARMS = ('full', 'static', 'a0', 'universal', 'universal_static', 'fixed', 'timecap', 'llm')


def fit_tables(y, vote, trend, classes, mass):
    counts = np.bincount(y * classes + vote, minlength=classes ** 2).reshape(classes, classes)
    static = (counts + 1) / (counts.sum(1, keepdims=True) + classes)
    tables = np.broadcast_to(static, (3, classes, classes)).copy()
    for i, sign in enumerate((-1, 0, 1)):
        if sign:
            keep = trend[np.arange(len(y)), y] == sign
            counts = np.bincount((y * classes + vote)[keep], minlength=classes ** 2).reshape(classes, classes)
            tables[i] = (counts + mass * static) / (counts.sum(1, keepdims=True) + mass)
    return tables


def possibilities(prob, trend, tables):
    classes = np.arange(prob.shape[1])
    evidence = tables[trend + 1, classes]
    return (prob[:, :, None] * evidence).argmax(axis=1)


def read_votes(source):
    rows = {}
    for line in (source / 'b_baseline_responses.jsonl').read_text().splitlines():
        r = json.loads(line)
        assert (r['temperature'], r['top_p'], r['seed'], r['max_tokens']) == (0, 1, 2026, 600)
        assert r['requested_model'] == 'deepseek-v4-flash'
        assert r['sample_id'] not in rows
        rows[r['sample_id']] = r['prediction']
    return rows


def run(out, source, parent, mass, reps):
    start = time.monotonic()
    dest = out / 'evaluation'
    dest.mkdir(exist_ok=False)
    rule = read(out / 'protocol.json')
    assert rule['training_seeds'] == list(SEEDS) and mass == 8 and reps == 5000
    skill = read(out / 'baseline_skill.json')
    votes = read_votes(source)
    baseline = pd.read_csv(parent / 'evaluation/predictions.csv', dtype={'model': str})
    lam = read(parent / 'evaluation/locked.json')['lambda_value']
    blocks = read(source / 'a_locked.json')['blocks']
    locked, results, daily = {}, [], []
    for ds in DATASETS:
        with np.load(source / f'{ds}.npz') as z:
            ids, y, probs, cal, sel = [z[k] for k in ('val_ids', 'val_y', 'base', 'calibration', 'select')]
        assert np.all(np.diff(cal) == 1) and np.all(np.diff(sel) == 1) and cal[-1] < sel[0] - 1
        observed = np.array([votes.get(s, -1) for s in ids])
        nc = probs.shape[-1]
        assert np.all((observed[np.r_[cal, sel]] >= 0) & (observed[np.r_[cal, sel]] < nc))
        eligible = ds in skill['eligible']
        for seed, p in zip([*map(str, SEEDS), 'ensemble'], [*probs, probs.astype(float).mean(0)]):
            trend = np.sign(np.diff(p, axis=0, prepend=p[:1])).astype(int)
            caltrend = trend[cal].copy()
            caltrend[0] = 0
            tables = fit_tables(y[cal], observed[cal], caltrend, nc, mass)
            locked[ds + '_' + seed] = dict(tables=tables.tolist(), cal_ids=ids[cal].tolist())
            raw = p[sel].argmax(1)
            pred = dict(a0=raw, llm=observed[sel], fixed=fusion(p[sel].astype(float), observed[sel], lam))
            active = {}
            for arm, signs in [('full', trend[sel]), ('static', np.zeros_like(trend[sel]))]:
                possible = possibilities(p[sel], signs, tables)
                answer_needed = np.any(possible != possible[:, :1], axis=1)
                always = possible[np.arange(len(sel)), observed[sel]]
                gated = possible[:, 0].copy()
                ix = np.flatnonzero(answer_needed)
                gated[ix] = possible[ix, observed[sel][ix]]
                np.testing.assert_array_equal(always, gated)
                u = 'universal' if arm == 'full' else 'universal_static'
                pred[u] = always
                pred[arm] = gated if eligible else raw
                active[arm] = answer_needed & eligible
            old = baseline[(baseline.dataset == ds) & (baseline.model == seed)].set_index('id').loc[ids[sel]]
            for arm, archive_col in [('a0', 'a0'), ('fixed', 'swap_encoder')]:
                np.testing.assert_array_equal(pred[arm], old[archive_col].to_numpy())
            np.testing.assert_array_equal(y[sel], old.y.to_numpy())
            pred['timecap'] = old.timecap_local.to_numpy()
            for arm in ARMS:
                results.append(dict(dataset=ds, model=seed, arm=arm, **{k:v for k,v in
                               metrics(y[sel], pred[arm], nc).items() if k in METRICS}))
            if seed == 'ensemble':
                daily.append(pd.DataFrame(dict(dataset=ds, id=ids[sel], y=y[sel], classes=nc,
                        full_call=active['full'], static_call=active['static'], **pred)))
    write(dest / 'tables.json', locked)
    table = pd.DataFrame(results)
    table.to_csv(dest / 'metrics.csv', index=False)
    pred = pd.concat(daily)
    pred.to_csv(dest / 'predictions.csv', index=False)
    overall = table.groupby(['model','arm'])[list(METRICS)].mean().reset_index()
    overall.to_csv(dest / 'seven.csv', index=False)
    rng = np.random.default_rng(2026)
    w_cache = {}
    group_draws = {}
    for ds, df in pred.groupby('dataset'):
        family = ds.split('_')[0]
        synced = family in ('weather', 'finance')
        key = family if synced else ds
        block = max(blocks[d] for d in DATASETS if d.startswith(family + '_')) if synced else blocks[ds]
        if key not in w_cache:
            w_cache[key] = weights(len(df), block, rng, reps)
        w = w_cache[key]
        for a in ARMS:
            group_draws[ds, a] = draws(df.y.to_numpy(), df[a].to_numpy(), df.classes.iloc[0], w)
    comparisons = {}
    for group, names in {**{d:[d] for d in DATASETS},'seven':DATASETS,'eligible':skill['eligible']}.items():
        df = pred[pred.dataset.isin(names)]
        for a, b in [('full', k) for k in ('a0','static','fixed','timecap','llm')] + [('universal','universal_static'), ('universal','a0')]:
            delta = {m:np.mean([group_draws[d,a][m]-group_draws[d,b][m] for d in names],axis=0) for m in METRICS}
            ok, ref = df[a] == df.y, df[b] == df.y
            comparisons[f'{group}/{a}-{b}'] = contrast(delta,int((ok & ~ref).sum()),int((ref & ~ok).sum()))
    write(dest / 'paired.json', comparisons)
    write(dest / 'audit.json', dict(seconds=time.monotonic()-start,script_sha=sha(__file__),
          protocol_sha=sha(out / 'protocol.json'),llm_sha=sha(source/'b_baseline_responses.jsonl'),
          cases=len(pred),active_calls=int(pred.full_call.sum()),reps=reps,shrinkage=mass,blocks=blocks,
          skill=skill['eligible'],test_used=False,baseline_replayed=True))
    print(overall[overall.model=='ensemble'].to_string(index=False))
    for b in ['a0','static','fixed','timecap','llm']:
        print(b,comparisons['seven/full-'+b]['metrics']['macro_f1'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--parent',type=Path,default=PARENT)
    parser.add_argument('--shrinkage',type=float,default=8)
    parser.add_argument('--reps',type=int,default=5000)
    args = parser.parse_args()
    run(args.out,args.source,args.parent,args.shrinkage,args.reps)
