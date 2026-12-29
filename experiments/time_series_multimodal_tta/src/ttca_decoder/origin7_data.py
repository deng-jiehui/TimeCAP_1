"""Original TimeCAP only. Embed the new 60/20/20 replay strictly before the prior 716 targets."""
import argparse
from pathlib import Path
import random
from time import monotonic
import numpy as np
from bound_data import labels, history, source, RUNS, gd
from ground_reader import publish, metadata

PRE = RUNS/'timecap_constrained_bert_d64_lr-1e4_bs-16_k5_s2022-26'
ORDER = ('weather_ny','weather_sf','weather_hs','finance_sp500','finance_nikkei',
         'healthcare_mortality','healthcare_positive')
assert set(ORDER) == set(gd.DS)
S = gd.SEEDS


def limits(n):
    return 3*n//5, 13*n//20, 4*n//5


def prepare(out):
    tic = monotonic()
    random.seed(2026)
    np.random.seed(2026)
    folder = out/'encoder'
    folder.mkdir(parents=True, exist_ok=False)
    prior = gd.read(PRE/'split.json')
    plan = dict(seed=2026, seeds=list(S), source=gd.sha(PRE/'split.json'), tasks={},
                split='Use every original training date preceding the earliest of the previous '
                      '716 and 1071 holdouts. 60% train, first 5% validation for early stopping, '
                      'remaining 15% calibration, 20% terminal. paper_bert.test means blind queries only.',
                scope='Historical development. These dates were available for older training and '
                      'calibration. No access to previously locked test/select outcomes. '
                      'No OOF. Only one final evaluation of this terminal sample.',
                population='All 7 original tasks. Mortality repaired in chronological order. '
                           'No substituted stations, panels or task averaging by size.',
                objective='Equal-seven fixed-classes mean Macro-F1 >=70, no negative point change '
                          'vs matched TimeCAP. Test both marginal and conditional contributions of '
                          'each switch, also zero-text, zero-terminal-language-vote and numerical controls.',
                source_code=gd.sha(__file__))
    for ds in ORDER:
        src = PRE/'encoder'/(ds+'.npz')
        spec = prior['tasks'][ds]
        assert gd.sha(src)==spec['input_sha256']
        with np.load(src, allow_pickle=False) as f:
            n = int(f['holdout'][0])
            prev = str(f['dates'][n])
            assert n == 4*len(f['ids'])//5 and prev == spec['windows']['holdout'][1]
            data = {k:f[k][:n] for k in ['x','dates','texts','ids']}
        a, c, b = limits(n)
        dates = data['dates']
        assert len(set(data['ids'])) == n and (dates[1:] > dates[:-1]).all() and dates[-1]<prev
        assert all(t.strip() and t!=gd.MISSING for t in data['texts'])
        y = labels(ds,c)
        assert len(y)==c
        if ds.startswith('healthcare'):
            np.testing.assert_array_equal(data['x'][1:c+1,-1,3]>(7.84 if ds==gd.MORT else 6.26),y)
        dest = folder/src.name
        publish(dest, lambda f:np.savez_compressed(f,**data, tr=np.arange(a), val=np.arange(a,c),
              test=np.arange(c,n), cal=np.arange(c,b), holdout=np.arange(b,n), train_y=y[:a],
              val_y=y[a:c]))
        splits = {k:[r-l,str(dates[l]),str(dates[r-1])] for k,l,r in [
            ('train',0,a), ('stop',a,c), ('cal',c,b), ('holdout',b,n)]}
        plan['tasks'][ds] = dict(windows=splits, input_sha256=gd.sha(dest),
                                 src_sha256=gd.sha(src), first_excluded=prev)
        print(ds, splits, flush=True)
    plan['seconds'] = monotonic()-tic
    metadata(out/'split.json', plan)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    prepare(p.parse_args().out)
