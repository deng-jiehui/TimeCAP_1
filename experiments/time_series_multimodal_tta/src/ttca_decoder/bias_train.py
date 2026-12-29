"""Fit and store all variants before any final evaluation. Every fit uses only a train prefix."""
from pathlib import Path
from time import monotonic
import numpy as np
import torch
import ground_data as gd
from ground_reader import metadata,publish
from eventllm_numeric import fit
import transport_bank as tb
from bias_state import signed_inputs,as_tensor,gradient,regression,posterior,METHODS,VARIANTS,LAGS
from bias_pre import FIN


def arrays(x):
    return x.detach().cpu().numpy()


def shift(a,valid):
    first=np.zeros_like(a[:1])
    return np.concatenate([first,a[:-1]])*valid[:,1,None,None]


def prepare(d,s,device):
    raw=signed_inputs(d,s)
    lags,clock,vix,jp,valid=raw
    ux=lags.copy()
    ix=np.arange(len(lags))[:,None]-np.arange(LAGS)[None,:]
    if jp:
        local=100*(d.x[:,-1,2]/d.x[:,-2,2]-1)
        ux[:,:,0]+=local[ix.clip(min=0)]*valid
    else:
        ux[:,:,0]+=lags[:,:,1]
    ahead=lags.copy()
    ahead[:,:,0]=shift(lags,valid)[:,:,0]
    def inputs(x):
        return as_tensor((x,clock,vix,jp,valid),device)
    return inputs(lags),inputs(ux),inputs(ahead),clock


def solve(d,s,device,folder,source):
    start=monotonic()
    base,raw,stale,clock=prepare(d,s,device)
    tr,q=[torch.as_tensor(a,device=device) for a in (d.tr,d.q)]
    target=torch.as_tensor(d.actual,dtype=torch.float64,device=device)
    n=len(d.val)
    assert np.array_equal(d.val,d.q[:n]) and d.tr[-1]+1==d.val[0] and d.val[-1]+1==d.q[n]
    cal=slice(0,n//2)
    y=np.bincount(d.train_y,minlength=3)/len(d.tr)
    prior=torch.as_tensor(y,device=device)
    cases,audit=tb.compute(d,s,device)
    fixed=cases["no_llm"][0]
    old=torch.as_tensor(audit["prob_old"],device=device)
    simple=(s.p[d.q]>1.).astype(int)+(s.p[d.q]>=-1.).astype(int)
    fixed_pred=dict(no_llm=fixed,transport=cases["transport"][0],neutral=np.ones(len(q),int),
        direct=simple,sameclock=np.where(clock[d.q]>0,fixed,1),case_adj=arrays((old/prior).argmax(1)),
        case_grad=arrays(gradient(old,cal)[0]))
    if source is not None:
        for k in ("no_llm","transport"):
            np.testing.assert_array_equal(source[k],np.tile(fixed_pred[k][n:],(3,1)))
    x=gd.scaled(np.column_stack(gd.numeric_cards(d.ds,d.x)),d.tr)
    ext=gd.scaled(s.events,d.tr)
    xlog=gd.scaled(np.c_[arrays(base[0]).reshape(len(x),-1),clock,clock==0],d.tr)
    fits=dict(domain=x,lr=np.c_[x,ext],logit=xlog)
    logs=[]
    preds=[]
    traces=[]
    folder.mkdir(parents=True)
    def call(p):
        r,cost=gradient(p,cal)
        return arrays(r),arrays(cost)
    for seed in gd.SEEDS:
        pred=fixed_pred.copy()
        trace=dict(prob_no_llm=arrays(old),sessions=clock[d.q],pivot=s.p[d.q])
        metrics=[]
        for key,design in fits.items():
            dst=folder/f"{key}_seed-{seed}.pt"
            rec=fit(design,d.train_y,3,seed,dst)
            prob=np.array(rec.pop("probs"))
            assert len(prob)==len(q)
            pred[key]=prob.argmax(1)
            trace["prob_"+key]=prob
            if key=="logit":
                pred["log_grad"],_=call(torch.as_tensor(prob,device=device))
            if source is not None and key!="logit":
                np.testing.assert_array_equal(pred[key][n:],source[key][gd.SEEDS.index(seed)])
            metrics.append(dict(arm=key,**rec))
        for arm in VARIANTS:
            tick=monotonic()
            dt=raw if arm=="raw_flat" else base
            theta,obj=regression(dt,target,tr,arm,seed)
            prob,info=posterior(theta,dt,target,tr,q,arm)
            trace["prob_"+arm]=arrays(prob)
            pred[arm],cost=call(prob)
            params={k:arrays(v).tolist() for k,v in info.items() if k not in ("location","scale")}
            if arm.startswith("lagged"):
                params={"lags":arrays(theta[6:]).tolist(),"exponent":params["exponent"]}
            if arm=="flat":
                pred["maximum"]=arrays(prob.argmax(1))
                pred["adjust"]=arrays((prob/prior).argmax(1))
                trace["mu"]=arrays(info["location"])
                trace["sigma"]=arrays(info["scale"])
                for k,mat in (("reset",base),("stale",stale)):
                    p,_=posterior(theta,mat,target,tr,q,arm,reset=(k=="reset"))
                    trace["prob_"+k]=arrays(p)
                    # Freeze both regression and calibration costs in these interventions.
                    freq,mass,tp=torch.as_tensor(cost,device=device)
                    denom=freq+mass
                    pred[k]=arrays(((p-tp/denom)/denom).argmax(1))
            dst=folder/f"{arm}_seed-{seed}.npz"
            publish(dst,lambda f:np.savez_compressed(f,theta=arrays(theta),cost=cost))
            metrics.append(dict(arm=arm,seed=seed,parameters=params,weights=gd.sha(dst),
                                 loss=obj,seconds=monotonic()-tick))
        assert set(pred)==set(METHODS),set(pred)^set(METHODS)
        assert all(v.shape==(len(q),) and np.isin(v,[0,1,2]).all() for v in pred.values())
        logs.extend(metrics)
        preds.append(pred)
        traces.append(trace)
    stack=lambda group:{k:np.stack([r[k] for r in group]) for k in group[0]}
    metadata(folder/"fit.json",dict(logs=logs,train=len(tr),calibration=n//2,
        training_counts=np.bincount(d.train_y).tolist(),seconds=monotonic()-start))
    return stack(preds),stack(traces)

