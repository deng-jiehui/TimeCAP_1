"""Paired fixed-ID scoring. Never pool repeated training seeds as independent samples."""
from collections import defaultdict
import csv
import numpy as np
import torch
from scipy.stats import binomtest,rankdata
from origin7_data import ORDER,S,gd
from origin7_base import PRIMARY,EXTRA
from origin7_system import METHODS
from guard_decode import majority

REPS=20000
FACTORS=(1,2,4)
METRICS=('f1','kappa','ba')
PAIRS=tuple(dict.fromkeys(PRIMARY+EXTRA+['full-'+k for k in METHODS if k!='full']+
      ['interaction','a-raw_a','a-base_rule','b-base_rule','full-base_rule',
       'full-a_rule','full-raw_a','plus_vote-full','exact-mean','exact-gradient',
       'b-domain','full-direct_rule','full-numeric_rule','full-no_issued_words']))
P=METHODS.index


def table(path,rows):
    if not rows:return
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def circular(n,b,reps,rng):
    assert 0<b<=n
    start=rng.integers(0,n,(reps,(n+b-1)//b))
    indices=((start[:,:,None]+np.arange(b))%n).reshape(reps,-1)[:,:n]
    offset=np.arange(reps)[:,None]*n
    a=np.bincount((indices+offset).ravel(),minlength=n*reps).reshape(reps,n)
    assert (a.sum(1)==n).all()
    return a


def weights(days,blocks,reps,seed,factor):
    """Resample common dates jointly across related tasks. Disjoint periods remain disjoint."""
    rng=np.random.default_rng(seed)
    out={ds:np.zeros((reps,len(d)),dtype=np.int16) for ds,d in days.items()}
    for domain in ['weather','finance','healthcare']:
        subset=[ds for ds in ORDER if ds.startswith(domain)]
        lookup={ds:{v:i for i,v in enumerate(days[ds].tolist())} for ds in subset}
        dates=sorted(set().union(*(lookup[ds].keys() for ds in subset)))
        spans=[]
        for date in dates:
            active=tuple(ds for ds in subset if date in lookup[ds])
            if not spans or spans[-1][0]!=active:spans.append((active,[]))
            spans[-1][1].append(date)
        for active,span in spans:
            b=min(len(span),factor*blocks[domain])
            w=circular(len(span),b,reps,rng)
            for ds in active:
                j=[lookup[ds][t] for t in span]
                out[ds][:,j]=w
    for ds,w in out.items():
        assert (w.sum(1)==len(days[ds])).all()
    return out


def draw_metrics(y,forecasts,w,k,dev):
    n=len(y)
    # One-hot confusion columns for all methods and seeds. All share one set of weights.
    pred=np.stack([forecasts[m] for m in METHODS])
    assert pred.shape==(len(METHODS),len(S),n)
    conf=np.eye(k*k)[y[None,None]*k+pred]
    cov=torch.as_tensor(conf.transpose(2,0,1,3).reshape(n,-1).copy(),device=dev,dtype=torch.float64)
    v=torch.as_tensor(np.vstack([np.ones((1,n)),w]),device=dev,dtype=torch.float64)
    val=[]
    for part in v.split(1024):
        cm=(part@cov).reshape(len(part),len(METHODS),len(S),k,k)
        actual=cm.sum(4)
        predicted=cm.sum(3)
        true=cm.diagonal(dim1=3,dim2=4)
        f=(2*true/(actual+predicted).clamp_min(1.)).mean(3)
        ba=(true/actual.clamp_min(1.)).sum(3)/(actual>0).sum(3).clamp_min(1.)
        expected=(actual*predicted).sum(3)
        kappa=(true.sum(3)*n-expected)/(n*n-expected).clamp_min(1.)
        val.append(torch.stack([f,kappa,ba],3).cpu().numpy())
    data=np.concatenate(val)
    return data[0],data[1:].mean(2)


def delta(scores,pair):
    if pair=='interaction':
        return scores[...,P('full'),:]-scores[...,P('a'),:]-scores[...,P('b'),:]+scores[...,P('base'),:]
    a,b=pair.split('-')
    return scores[...,P(a),:]-scores[...,P(b),:]


def holm(values):
    order=np.argsort(values)
    n=len(values)
    out=np.empty(n,dtype=float)
    out[order]=np.minimum(1.,np.maximum.accumulate(np.asarray(values)[order]*np.arange(n,0,-1)))
    return out


def mcnemar(a,b,y):
    pos=int(((a==y)&(b!=y)).sum())
    neg=int(((b==y)&(a!=y)).sum())
    return dict(fixes=pos,harms=neg,flips=int((a!=b).sum()),
        mcnemar_p=float(binomtest(pos,pos+neg).pvalue) if pos+neg else 1.)


def scores(point,n):
    rows=[]
    ranks=np.array([rankdata(-point[ds][:,:,0].mean(1),method='average') for ds in ORDER])
    for idx,ds in enumerate((*ORDER,'equal7')):
        for i,key in enumerate(METHODS):
            r=dict(dataset=ds,arm=key,n=n[ds])
            for j,name in enumerate(METRICS):
                a=point[ds][i,:,j]
                r.update({name:float(a.mean()),name+'_sd':float(a.std(ddof=1))})
                for seed,v in zip(S,a):
                    r[name+'_'+str(seed)]=float(v)
            r['rank_all_controls']=float(ranks[idx,i] if idx<len(ORDER) else ranks[:,i].mean())
            rows.append(r)
    return rows


def contrasts(point,draw,truth,decisions,factor):
    rows=[]
    prefix='equal7'
    decisions={**decisions,prefix:{k:np.concatenate([decisions[ds][k] for ds in ORDER]) for k in METHODS}}
    truth={**truth,prefix:np.concatenate([truth[ds] for ds in ORDER])}
    for ds in (*ORDER,prefix):
        m=point[ds].mean(1)
        seen={}
        for pair in PAIRS:
            observed=delta(m,pair)
            reps=delta(draw[ds],pair)
            # Family-wise intervals refer to F1 only. Kappa, BA and ordinary pairs are supplementary.
            family='primary' if pair in PRIMARY else 'controls' if pair in EXTRA else 'diagnostic'
            size=len(PRIMARY) if family=='primary' else len(EXTRA) if family=='controls' else 1
            p_adj=.025/size
            r=dict(dataset=ds,pair=pair,block_factor=factor,family=family)
            for j,key in enumerate(METRICS):
                v=reps[:,j]
                change=float(observed[j])
                lo,hi=np.quantile(v,[.025,.975])
                r.update({key:change,key+'_lo':float(lo),key+'_hi':float(hi)})
                if key=='f1':
                    p=(1+int((np.abs(v-change)>=abs(change)-1.e-14).sum()))/(1+len(v))
                    if np.ptp(v)<1.e-12:p=1.
                    low,high,lower7,lower35=np.quantile(v,[p_adj,1-p_adj,.05/7,.05/35])
                    r.update(family_low=float(low),family_high=float(high),lower7=float(lower7),
                        lower35=float(lower35),centered_p=p,holm_p=None)
            if pair=='interaction':
                r.update(fixes=None,harms=None,flips=None,mcnemar_p=None)
            else:
                a,b=pair.split('-')
                r.update(mcnemar(decisions[ds][a],decisions[ds][b],truth[ds]))
            seen[pair]=r
            rows.append(r)
        for members in (PRIMARY,EXTRA):
            adjusted=holm([seen[k]['centered_p'] for k in members])
            for k,v in zip(members,adjusted): seen[k]['holm_p']=float(v)
    return rows


def analyse(truth,forecasts,dates,blocks,dev):
    n={k:len(y) for k,y in truth.items()}
    n['equal7']=sum(n.values())
    decisions={}
    for ds in ORDER:
        k=3 if ds.startswith('finance') else 2
        decisions[ds]={key:majority(v,k) for key,v in forecasts[ds].items()}
    output=[]
    all_scores=None
    for f in FACTORS:
        w=weights(dates,blocks,REPS,2026,f)
        point,draw={},{}
        for ds in ORDER:
            k=3 if ds.startswith('finance') else 2
            point[ds],draw[ds]=draw_metrics(truth[ds],forecasts[ds],w[ds],k,dev)
            for i,arm in enumerate(METHODS):
                for j,pred in enumerate(forecasts[ds][arm]):
                    alt=gd.metrics(truth[ds],pred,k)
                    target=[alt[u] for u in ('macro_f1','kappa','balanced_accuracy')]
                    np.testing.assert_allclose(point[ds][i,j],target,atol=1.e-12,rtol=0.)
        point['equal7']=np.mean([point[t] for t in ORDER],axis=0)
        draw['equal7']=np.mean([draw[t] for t in ORDER],axis=0)
        output.extend(contrasts(point,draw,truth,decisions,f))
        frame=scores(point,n)
        if all_scores is not None:assert all_scores==frame
        all_scores=frame
    return all_scores,output,decisions
