"""Predeclared secondary check on a separate, unused chronological select block.

Forecast max change over the next 4 hours in 8 ordered bins. All four
observations lie strictly in the latter half of validation before the main
test period. Never tune or recalibrate a model here.
"""
import argparse
from pathlib import Path
from time import monotonic
import torch
import numpy as np
from unify_freeze import (gd,verify,device,metadata,ext,weights,payload,SEEDS,ARMS,seal,OUTPUT,
                          H,normal,value,BLOCKS)
from unify_model import increments
from unify_score import analyse,contrasts,LONG
from unify_queries import Query

GRID = [-2.,-1.,-.5,0.,.5,1.,2.]
KEYS = ('ETTh1','ETTh2')


def index(d):
    take = d.val[len(d.val)//2:-3]
    assert np.all(np.diff(take)==1) and take[-1]+3==d.val[-1] and take[-1]+3<d.test[0]
    return take


@torch.inference_mode()
def freeze(root,out,physical):
    t0 = monotonic()
    out.mkdir()
    dev = device(physical)
    np.random.seed(2026)
    torch.manual_seed(2026)
    metadata(out/'plan.json',dict(primary='Mean RPS and F1, frozen forecast versus fixed Gaussian, direct, no-history and dependence controls.',
             window=4,thresholds=GRID,keys=KEYS,group='ett',blocks=[BLOCKS['ett'],LONG['ett']],
             role='separate ETT select; after primary and LLM predictions locked, before any evaluation',
             physical=physical,logical=gd.GPU[physical],seeds=SEEDS,code=gd.sha(__file__),
             core=verify(root,'lock.json'),language=verify(root/'llm','lock.json')))
    assert not (root/'evaluation').exists()
    for key in KEYS:
        d = ext.windows(key)
        ix = index(d)
        data = dict(ids=d.ids[ix],dates=d.dates[ix])
        sl = np.arange(ix[0]-H-1,ix[-1]+1)
        history = torch.as_tensor(d.x[sl],device=dev,dtype=torch.float)
        h,s = increments(history)
        cuts = (h.new_tensor(GRID)[:,None]/torch.arange(1,5,device=dev).sqrt()).expand(len(h),-1,-1)
        q = Query(h,torch.ones_like(s),cuts)
        query = q.slice(slice(1,None))
        for seed in SEEDS:
            torch.manual_seed(seed)
            nets = {k:weights(root,k,seed,dev) for k in ('init','law','static','flat','shuffled','gaussian')}
            net = nets.pop('law')
            pred = {k:n.probabilities(*query) for k,n in nets.items()}
            pred.update(unified=net.probabilities(*query),fixed=normal(query.cuts),
                        stale=net.probabilities(*q.slice(slice(None,-1))),
                        nested=net.probabilities(*query,pooling='nested'),
                        independent=net.probabilities(*query,pooling='independent'))
            assert set(pred)==set(ARMS)
            for mode,p in pred.items():
                prob,decision=value(p,ix)
                data.setdefault('prob_'+mode,[]).append(prob)
                data.setdefault(mode,[]).append(decision)
            for k,alias in [('unified','argmax'),('fixed','fixed_max')]:
                data.setdefault(alias,[]).append(pred[k][H:].argmax(-1).cpu().numpy())
        payload(out/(key+'.npz'),**data)
    seal(out,'lock.json',t0)


def score(root,out):
    start = monotonic()
    plan=gd.read(out/'plan.json')
    assert gd.sha(__file__)==plan['code'] and gd.sha(root/'lock.json')==plan['core']
    lock=verify(out,'lock.json')
    dest=out/'evaluation'
    dest.mkdir()
    metadata(dest/'start.json',dict(lock=lock))
    tasks={}
    for key in KEYS:
        d = ext.windows(key)
        ix = index(d)
        # Read all four historical outcomes from the final history of this forecast.
        # The most recent row used has its input ending at val[-1], never beyond.
        loc = ix+4
        assert loc[-1]==d.test[0]
        x = d.x[ix]
        np.testing.assert_array_equal(d.x[loc,:-4],x[:,4:])
        s = np.maximum(1.e-6,np.sqrt(np.square(np.diff(x[:,-17:],axis=1)).mean(1)))
        z = (d.x[loc,-4:].max(1)-x[:,-1])/s
        y = (z[:,None]>np.array(GRID)).sum(1)
        with np.load(out/(key+'.npz')) as f:
            np.testing.assert_array_equal(f['ids'],d.ids[ix])
            np.testing.assert_array_equal(f['dates'],d.dates[ix])
            tasks[key] = dict(y=y,group='ett',ids=f['ids'],dates=d.clock[ix],stamp=f['dates'],n_classes=8,
                pred={k:f[k] for k in [*ARMS,'argmax','fixed_max']},prob={k:f['prob_'+k] for k in ARMS})
    for folder,blocks in [('peak',BLOCKS),('peak_long',LONG)]:
        analyse(tasks,contrasts(False),blocks,dest/folder)
    seal(dest,'receipt.json',start)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=OUTPUT)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--physical',type=int,required=True,choices=list(gd.GPU))
    p.add_argument('stage',choices=['freeze','score'])
    a=p.parse_args()
    if a.stage=='freeze':
        freeze(a.root,a.dest,a.physical)
    else:
        score(a.root,a.dest)
