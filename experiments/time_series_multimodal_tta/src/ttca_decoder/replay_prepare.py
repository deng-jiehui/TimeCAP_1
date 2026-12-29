"""Replay the original TimeCAP reader on the old train prefix only."""
import argparse
from pathlib import Path
import random
import numpy as np
import ground_data as gd
import unify_data as ud
from ground_reader import publish


def split(n):
    a, b = 3*n//5, 4*n//5
    c = (a+b)//2
    return a, c, b


def prepare(out):
    random.seed(2026)
    np.random.seed(2026)
    dest = out/'encoder'
    dest.mkdir(parents=True, exist_ok=False)
    plan = dict(seed=2026, training_seeds=gd.SEEDS, source='Original train prefixes only. Development replay.',
                split='60/20/20 chronological. Validation divided into early stopping and calibration. '
                      'paper_bert val = early stopping, test = unlabeled calibration then replay holdout.',
                tasks={})
    for ds in gd.DS:
        source = ud._encoder(ds)
        with np.load(source, allow_pickle=False) as z:
            n = len(z['tr'])
            np.testing.assert_array_equal(z['tr'], np.arange(n))
            data = {k:z[k][:n] for k in ('ids','dates','texts','x')}
        a, c, b = split(n)
        days = data['dates']
        assert np.all(days[1:] > days[:-1]) and len(set(data['ids'])) == n
        assert all(t.strip() and t != gd.MISSING for t in data['texts'])
        y = ud.train_labels(ds, c)
        target = dest/(ds+'.npz')
        publish(target, lambda f:np.savez_compressed(
            f, **data, tr=np.arange(a), val=np.arange(a,c), test=np.arange(c,n),
            train_y=y[:a], val_y=y[a:], cal=np.arange(c,b), holdout=np.arange(b,n)))
        windows = {k:[int(r-l),str(days[l]),str(days[r-1])] for k,l,r in
                   [('train',0,a), ('stop',a,c), ('cal',c,b), ('holdout',b,n)]}
        plan['tasks'][ds] = dict(windows=windows, source_sha256=gd.sha(source), input_sha256=gd.sha(target))
        print(ds, windows, flush=True)
    gd.write(out/'split.json',plan)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    prepare(p.parse_args().out)
