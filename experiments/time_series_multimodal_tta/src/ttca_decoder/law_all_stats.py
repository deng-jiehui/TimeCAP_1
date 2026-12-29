"""Evaluate locked methods on matching IDs and mixed time axes."""
import numpy as np
from ground_score import evaluate
from unify_stats import paired
from unify_score import majority
from unify_freeze import metadata, SEEDS, table
from law_stats import _columns, _changes


def analyse(tasks, arms, blocks, dest):
    controls=[m for m in arms if m!='full']
    pairs=[('full',m) for m in controls]
    votes={ds:{k:majority(v,t['n_classes']) for k,v in t['pred'].items()} for ds,t in tasks.items()}
    hard=evaluate(tasks,pairs,blocks,5000,2026,SEEDS,votes)
    soft=paired(tasks,pairs,blocks,5000,2026)
    assert hard['config']['groups']==soft['config']['groups']
    eq=hard['config']['aggregate']
    flips=_changes(tasks,controls,votes,eq)
    scores,deltas=[],[]
    for ds in hard['scores']:
        n=flips[ds][controls[0]]['n']
        for arm in arms:
            a={**hard['scores'][ds][arm],**soft['scores'][ds].get(arm,{})}
            row=dict(ds=ds,arm=arm,n=n,**_columns(a,False))
            if arm in ('fixed','empirical'):
                for k in a:
                    assert np.ptp(a[k]['seeds'])==0
                    row[k+'_sd']=None
            scores.append(row)
        for arm in controls:
            tag='full-'+arm
            a={**hard['pairs'][ds][tag],**soft['pairs'][ds].get(tag,{})}
            counts=hard['pairs']['pooled' if ds==eq else ds][tag]['mcnemar']['primary']
            assert counts['corrected']+counts['hurt']<=flips[ds][arm]['flip_majority']
            deltas.append(dict(ds=ds,new='full',reference=arm,**flips[ds][arm],**counts,**_columns(a,True)))
    dest.mkdir()
    table(dest/'scores.csv',scores)
    table(dest/'pairs.csv',deltas)
    metadata(dest/'categorical.json',hard)
    metadata(dest/'probability.json',soft)
