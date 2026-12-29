"""Base skill on the public development prefix. No archive, planner or decision layer."""
import argparse
from collections import Counter
from pathlib import Path
from time import monotonic
import numpy as np
from common import (HERE, DEV, DEV_LOCK, QUESTIONS, SEEDS, N_ESTIMATORS, CK, PHYSICAL_TO_LOGICAL, dataset,
                    device, seed, read, sha, bundle, publish, table, receipt)
from foundation import history, predict


def majority(hard, k):
    # In a three-way tie the first seed is used. The tiny term cannot change a plurality.
    return (np.eye(k)[hard].sum(0) + 0.1 * np.eye(k)[hard[0]]).argmax(1)


def skill(y, hard, k, reps=10000):
    assert len(y) == len(hard)
    cm = np.bincount(y * k + hard, minlength=k*k).reshape(k, k)
    support = cm.sum(1)
    present = support > 0
    chance = support @ cm.sum(0) / len(y)**2
    correct = int(cm.trace())
    kap = (correct / len(y) - chance) / (1. - chance) if chance < 1 else None
    bal = float((cm.diagonal()[present] / support[present]).mean())
    gen = np.random.default_rng(2026)
    # With both margins fixed, kappa is monotone in integer hits. Ties count against skill.
    hits = sum(int(np.count_nonzero(gen.permutation(hard) == y) >= correct) for _ in range(reps))
    pval = (1 + hits) / (reps + 1)
    informative = (present.all() and kap is not None and kap > 0 and pval < 0.05)
    return dict(n=len(y), support=support.tolist(), predicted=cm.sum(0).tolist(),
                kappa=kap, balanced_accuracy=bal, permutations=reps, p=pval,
                role="informative" if informative else "negative control")


def run(args):
    seed()
    start = monotonic()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    dest = out / 'base'
    dest.mkdir(exist_ok=True)
    assert not (out / 'preflight.json').exists()
    hw = device(args.physical)
    predictions, rows, detail = {}, [], []
    import torch, sklearn, importlib.metadata
    for spec in QUESTIONS:
        key = spec['file']
        d = dataset(spec)
        t = monotonic()
        path = dest / (key + '.npz')
        if path.exists():
            check = read(path.with_suffix('.json'))
            assert check['sha256'] == sha(path) and check['model'] == sha(HERE/'foundation.py')
            with np.load(path) as z:
                base = z['prob']
                np.testing.assert_array_equal(z['ids'], d.ids[d.m:])
        else:
            base = predict(history(d), d.y, hw, check=True)
            publish(path.with_suffix('.json'), dict(model=sha(HERE/'foundation.py'), **receipt(t),
                    sha256=bundle(path, prob=base, ids=d.ids[d.m:], dates=d.dates[d.m:], cutoff=d.cutoff[d.m:])))
        predictions[key] = sha(path)
        assert base.shape == (len(SEEDS), d.n, d.k)
        with np.load(DEV/'encoder'/(key+'.npz')) as data:
            y = data['valid_y']
        result = dict(task=key, **skill(y, majority(base.argmax(2), d.k), d.k))
        rows.append(result)
        print(result, round(monotonic()-t, 2), flush=True)
        for s, probs in zip(SEEDS, base):
            detail.append(dict(task=key, seed=s, **skill(y, probs.argmax(1), d.k)))
    meta = dict(seeds=SEEDS, n_estimators=N_ESTIMATORS, checkpoint=sha(CK),
                dev_manifest=DEV_LOCK, predictions=predictions, total=sum(r['n'] for r in rows),
                preflight=table(out/'preflight.csv', rows), per_seed=table(out/'preflight_seeds.csv', detail),
                spec=sha(HERE/'questions.json'), no_selection=True, split='historical development',
                code={k:sha(HERE/k) for k in ('common.py','foundation.py','preflight.py','fetch_weights.py')},
                versions={'torch':torch.__version__,'tabicl':importlib.metadata.version('tabicl'),
                          'numpy':np.__version__,'sklearn':sklearn.__version__},
                physical=args.physical, logical=PHYSICAL_TO_LOGICAL.get(args.physical), **receipt(start))
    assert meta['total'] == 881
    publish(out/'preflight.json', meta)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--physical', type=int, choices=PHYSICAL_TO_LOGICAL, default=None)
    run(p.parse_args())
