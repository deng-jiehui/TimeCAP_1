"""Diagnostic of whether an across-publication ordering can be translated into a forecast.

No claim of single-request cost. Use only saved training data forecasts in this diagnostic.
Each forecast is reset to its own local intercept, covariance and scale, using past predictions only.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_partition import (FOLDER,DESCRIPTOR,MEASURE,BULLETIN,CONTRACT,CALENDAR,
   AXES,SMOOTH,EPS,CAP,MEAN,MARGINAL,MINIMUM,matrix,partitions,proportions,move,
   load,mark as indexed,signal,fit)
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_data import fixed
from value_casebook import CONTRACT as RULES,frequency
from value_assimilate import limit
import re,value_partition,value_seek,value_casebook
from value_sensors import PORT
from value_earmarks import labels
from value_inspection import assess
from value_backcast import delivery
from value_stipulate import TRIAL as STRONG
from value_rebuttal import TRIAL as CHALLENGE
from value_witnesses import trends
from scipy.special import expit,logit
import value_earmarks,value_inspection,value_witnesses

from value_replicates import (HOME,OVERALL,PARALLEL,DURATION,LEVELS,TEXTS,MIN_COVERAGE,
        MIN_REPLICATES,REGULAR,FLOOR,EVAL,HOLD,CUTOFF,structure,pool,signal_ as math_,
        stamp as origin,material)
from value_swap import base
from value_conditions import value
import value_replicates,value_conditions
from value_probes import forecasts,name as probe
from value_routes import HORIZON,COLD
from scipy.special import softmax
import value_probes
from scipy.linalg import helmert

LOCATION=HOME/'ordering'
KINDS=('regular','issued','short','all_issued')
METHODS=('linear','logarithmic','move','rotate','conditional','innovation','orthogonal')
FIRST='regular'
EPSILON=1.e-5
MINIMUM=10
BALANCE=.5
LIMIT=2.
SMALL=1.e-4


def contrast(p):
    return np.log(p.clip(EPSILON,1.))@helmert(p.shape[-1]).T


def compose(p):
    return softmax(p@helmert(p.shape[-1]+1),axis=-1)


def moments(x):
    return x.mean(1),x-x.mean(1,keepdims=True)


def covariance(x):
    v=x.swapaxes(-1,-2)@x/len(x[0])
    radius=np.trace(v,axis1=1,axis2=2)/v.shape[-1]
    return v+(radius*.1+SMALL)[:,None,None]*np.eye(v.shape[-1])


def root(x,power):
    w,v=np.linalg.eigh(x)
    return ((v*w[:,None,:].clip(min=SMALL)**power)@v.swapaxes(-1,-2))


def transport(q,p,m,n):
    u,x=moments(q);v,y=moments(p)
    a=covariance(x);b=covariance(y)
    c=root(a,.5);d=root(a,-.5)
    t=d@root(c@b@c,.5)@d
    result=np.einsum('bi,bij->bj',m-u,t)
    return result+v,(result-(n-v))


def residue(x,y,t):
    u,a=moments(x);v,b=moments(y)
    w=np.linalg.solve(covariance(a),a.swapaxes(1,2)@b/x.shape[1])
    return v+np.einsum('bi,bij->bj',t-u,w)


def readout(p,q,reference,times):
    assert q.shape==reference.shape==p.shape and p.shape[1]==len(times)
    m,n,k=p.shape
    y,d,a=[contrast(x)for x in (p,q,reference)]
    blank={key:p.copy()for key in METHODS[3:]}
    for i,ts in enumerate(times):
        end=times.searchsorted(ts,'left')
        if end<MINIMUM:continue
        history_=slice(max(0,end-HORIZON),end)
        past=y[:,history_];u=d[:,history_];raw=a[:,history_]
        r=transport(u,past,d[:,i],y[:,i])[0]
        v=transport(raw,past,a[:,i],y[:,i])[0]
        g=residue(past,u,y[:,i]);f=residue(past,raw,y[:,i])
        modes=dict(rotate=r-y[:,i],conditional=d[:,i]-g,innovation=r-v,
                 orthogonal=d[:,i]-g-(a[:,i]-f))
        for key,s in modes.items():
            norm=np.linalg.norm(s,axis=1,keepdims=True)
            step=s/np.maximum(1.,norm/LIMIT)
            blank[key][:,i]=compose(y[:,i]+BALANCE*step)
    return dict(linear=p*(1.-BALANCE)+q*BALANCE,
         logarithmic=compose(y+BALANCE*(d-y)),move=compose(y+d-a),**blank)


def examine(t,s):
    z,values=forecasts(t,s);p=z['p']
    packs={'unchanged':p}
    for v in KINDS:
        for key,q in readout(p,values[v],values[FIRST],z['times']).items():
            if v==FIRST and key in ('move','innovation','orthogonal'):continue
            packs[v+'_'+key]=q if t in informative()else p
    return z,packs


def run(s):
    f=LOCATION/(s+'.json')
    tic=monotonic()
    cfg=dict(source=sha(Path(__file__)),records=sha(probe(s)),incumbent=sha(STAMP),controls=list(KINDS),
        systematic='diagnostic only',seeds=list(SEEDS),seed=SEED,weight=BALANCE,min_pairs=MINIMUM,
        scale=LIMIT,history=HORIZON,stage=s)
    if f.exists():
        assert read(f)['cfg']==cfg and sha(f.with_suffix('.csv'))==read(f)['report']
        return
    assert s in ('fit','cal') and not (OUT/'frozen.json').exists()
    rows=[];scores=defaultdict(list)
    for t in TASKS:
        z,m=examine(t,s)
        y=training(t)[z['ix']]
        for arm,q in m.items():
            np.testing.assert_allclose(q.sum(-1),1.,atol=1.e-8)
            d=metrics(z,y,posterior(z,q),q);rows.append(dict(task=t,arm=arm,**d))
            scores[arm].append([d['macro_f1'],d['auroc'],d['brier']])
    for arm,v in scores.items():
        print(s,arm,*(round(r*100.,3)for r in np.nanmean(v,0)))
    publish(f,dict(cfg=cfg,report=table(f.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',nargs='+',choices=('fit','cal'))
    for s in p.parse_args().stages:run(s)
