"""Numerical controls before decoder iteration. No language calls or main holdout labels."""
import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.special import ndtr
import torch
from ground_baseline import device
from ground_reader import metadata
from guard_decode import majority
from bound_data import gd,history,split,source,labels
from unify_data import EARLY,inputs,train_labels
from replay_model import acquire,native
from paper_evidence import align


def diagnose(y,p,k,seed=2026):
    ans=gd.skill(y,p,k,seed,10000)
    ans['block']=int(gd.choose_block(y,p))
    ans['informative']=bool(len(y)>30 and ans['kappa']>0 and ans['kappa_permutation_p']<.05)
    return ans


def early(ds):
    """Separate early financial market diagnostics. Use only first 80% of its training prefix."""
    d=inputs(ds)
    n=len(d.tr)
    a,b=3*n//5,4*n//5
    y=train_labels(ds)[:b]
    for key in ('x','ids','dates','pivot','sessions','events','cut','ok','issued'):
        setattr(d,key,getattr(d,key)[:b])
    d.tr=np.arange(a)
    d.name=ds
    d.ds=ds.removeprefix('early_')
    d.k=3
    col=2 if ds.endswith('nikkei') else 0
    np.testing.assert_array_equal(np.digitize(100*np.diff(d.x[:,-1,col])/d.x[:-1,-1,col],[-1,1]),y[:-1])
    return d,y


def finance_prior(d,move):
    """Simple return reference using lagged realized and implied volatilities."""
    col=2 if d.ds.endswith('nikkei') else 0
    h=100*np.diff(np.log(d.x[:,-17:,col]),axis=1)
    sigma=np.sqrt(np.sqrt((h*h).mean(1))*d.x[:,-2,1]/np.sqrt(252)).clip(.01)
    lo=ndtr((100*np.log(.99)-move)/sigma)
    hi=ndtr((move-100*np.log(1.01))/sigma)
    return np.stack([lo,1-lo-hi,hi],1)


def show(ds,stats):
    for name,m in stats.items():
        print(ds,name,m['n'],'kappa %.4f BA %.4f p %.4g'%(m['kappa'],m['balanced_accuracy'],
              m['kappa_permutation_p']),m['informative'],flush=True)


@torch.no_grad()
def run(out,physical):
    tic=monotonic()
    # physical 0/1/2/3 -> logical 2/3/0/1, before torch initializes CUDA.
    dev=device(physical)
    np.random.seed(2026)
    torch.manual_seed(2026)
    checks={}
    for ds in gd.DS:
        with np.load(out/'bert'/(ds+'.npz')) as z:
            a,c,b=split(len(z['ids']))
            d=history(out,ds,b)
            bert=majority(z['logits'][:,c-a:b-a].argmax(-1),d.k)
        y=labels(ds,b)[c:b]
        e=acquire(d,c,dev,source(ds))
        if d.group=='weather':
            pred=(torch.special.ndtr(e.weather.cuts).prod(-1).flatten()<.5).cpu().numpy()
        elif d.group=='finance':
            obs=align(d,source(ds))
            pred=finance_prior(d,100*np.log1p(obs.p/100))[c:].argmax(1)
        else:
            pred=(native(d,c,dev).cuts.squeeze()<0).cpu().numpy()
        checks[ds]=dict(bert=diagnose(y,bert,d.k),numeric=diagnose(y,pred.astype(int),d.k))
        show(ds,checks[ds])
    for ds in EARLY:
        d,y=early(ds)
        a=len(d.tr)
        p=finance_prior(d,100*np.log1p(d.pivot/100))[a:]
        checks[ds]=dict(numeric=diagnose(y[a:],p.argmax(1),d.k))
        show(ds,checks[ds])
    metadata(out/'numerical_preflight.json',dict(physical=physical,seed=2026,seconds=monotonic()-tic,
         code=gd.sha(__file__),results=checks,early='60/20/20 of older training records, 2nd segment only',
         note='Preliminary numerical reports. Seven TimeCAP tasks excluded from method selection. '
              'P4 preflight required again after one frozen reader batch.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--physical',type=int,choices=range(4),required=True)
    a=p.parse_args()
    run(a.out,a.physical)
