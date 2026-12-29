"""Predictions on fresh, multi-slot panels. Every arm is locked before scoring."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from law_panel import panels,WARM
from law_train import (MODES,STORED,load_model,DESIGN,OUT,OUTPUT,device,pack,
                        gd,verify,seal,sources,metadata,table)
from unify_model import features,integrate,distribution,increments,decide
from unify_freeze import payload

GROUPS=('city','air','fx','two','three')
# One confirmatory family on city; the same analysis is repeated as replication
# in air and FX. Only prespecified blocks, no target calibration of the model.
BLOCKS=dict(city=28,air=28,fx=10,two=28,three=28)
LONG=dict(city=112,air=112,fx=40,two=56,three=56)
INTERVENTIONS=('freeze_rho','empirical')
PRIMARY=tuple(m for m in (*MODES,*STORED,*INTERVENTIONS) if m!='full')
NAMES=('full',*PRIMARY)
CUTS=(-.5,.5)
CODE=['law_predict','law_panel','law_train','law_stats','law_score','law_factorial','unify_replication',
      'unify_model','unify_train','unify_sources','ground_score','unify_stats','unify_freeze']


def make_query(x,dev,horizon=4):
    delta=np.diff(x,axis=1)
    s=np.maximum(np.sqrt(np.mean(delta**2,axis=1)),1.e-6)
    h=torch.tensor(delta/s[:,None],device=dev,dtype=torch.float32)
    mask=h.new_ones(len(h),1)
    b=h.new_tensor(CUTS)[:,None]/torch.arange(1,horizon+1,device=dev).sqrt()
    return (h,mask,b.expand(len(h),-1,-1)),s


def empirical(h,horizon=4):
    # 13 complete four-step subpaths, unit scale from the same 16 past changes.
    windows=h.unfold(1,horizon,1)
    path=windows@torch.ones(horizon,horizon,device=h.device).triu()
    peak=path.amax(2)
    label=(peak[:,:,None]>h.new_tensor(CUTS)).sum(-1)
    counts=(label[:,:,None]==torch.arange(3,device=h.device)).float().sum(1)
    return (counts+.5)/(counts.sum(1,keepdim=True)+1.5)


def same_margins(net,q,rho):
    h,m,cuts=q
    theta=net.head(net.encoder(features(h,m)))
    w,u,s=theta[:,:9].chunk(3,-1)
    z=(cuts[...,None]-u[:,None,None,:])*torch.exp(-s[:,None,None,:].clamp(-4,3))
    f=(w.softmax(-1)[:,None,None,:]*z.sigmoid()).sum(-1)
    return distribution(integrate(f,rho))


def calibration_rho(net,cal):
    # Equal source-field mean, not a fitted target scalar.
    u,n,_=cal
    h=u[:,:16]
    z=net.rho(h,h.new_ones(len(h),1))
    return torch.stack([chunk.mean() for chunk in torch.split(z,n.tolist())]).mean()


def arguments(root):
    return dict(training=verify(root,'train_lock.json'),previous=verify(OUTPUT,'train_lock.json'),
        seeds=gd.SEEDS,config=DESIGN,primary=PRIMARY,
        test='city only. full minus each probability control, lower RPS better. Holm within the full family.',
        replications='air and fx reserved latter validation; two (T=2) and three (T=3) first and second halves of city select, respectively. Separate families.',
        intervals='5000 circular date draws, three paired seeds. Holm p from centered two-sided block bootstrap.',
        blocks=BLOCKS,sensitivity=LONG,warm=WARM,cuts=CUTS,clock='first future stamp',
        outcome='maximum of T raw subsequent observations minus last, divided by RMS of prior 16 changes',
        missing='forecast all candidates with complete history. Drop missing targets only after blind lock.',
        decision='one shared macro F1 policy with 64 past soft forecasts; argmax for full as hard-only alternative',
        code={name:gd.sha(gd.HERE/(name+'.py')) for name in CODE})


@torch.inference_mode()
def run(root,physical):
    t0=monotonic()
    dev=device(physical)
    torch.manual_seed(2026)
    np.random.seed(2026)
    reg=arguments(root)
    assert gd.read(root/'training.json')['code']==gd.sha(gd.HERE/'law_train.py')
    reg.update(physical=physical,logical=gd.GPU[physical],gpu=torch.cuda.get_device_name())
    metadata(root/'protocol.json',reg)
    cal=pack([m.cal for m in sources().values()],dev)
    networks=[]
    constants={}
    for seed in gd.SEEDS:
        nets={k:load_model(root,k,seed,dev) for k in (*MODES,*STORED)}
        constants[seed]=float(calibration_rho(nets['full'],cal))
        networks.append(nets)
    rows=[]
    info={}
    for group in GROUPS:
        t=monotonic()
        data=panels(group)
        info[group]={ds:d.info for ds,d in data.items()}
        names=list(data)
        sizes=[len(d.ids) for d in data.values()]
        x=np.concatenate([d.x for d in data.values()])
        horizon=data[names[0]].info['horizon']
        q,s=make_query(x,dev,horizon)
        assert q[0].shape==(len(x),16) and torch.isfinite(q[0]).all()
        store={ds:{} for ds in names}
        start=np.r_[0,np.cumsum(sizes)[:-1]]
        for seed,nets in zip(gd.SEEDS,networks):
            net=nets['full']
            rho=net.rho(q[0],q[1])
            out={m:n.probabilities(*q) for m,n in nets.items()}
            out.update(freeze_rho=same_margins(net,q,constants[seed]),empirical=empirical(q[0],horizon))
            torch.testing.assert_close(out['full'],same_margins(net,q,rho.unsqueeze(1)),atol=3e-6,rtol=1.e-5)
            assert set(out)==set(NAMES)
            for ds,w,n in zip(names,start,sizes):
                store[ds].setdefault('rho',[]).append(rho[w+WARM:w+n,0].cpu().numpy())
            for mode,p in out.items():
                assert torch.isfinite(p).all() and p.min()>=0
                torch.testing.assert_close(p.sum(-1),torch.ones_like(p[:,0]),atol=1.e-6,rtol=0)
                # All 64 warm-up rows per series discarded. A retained decision
                # can never see a preceding series, even when batching fields.
                labels=decide(p,WARM)
                for ds,w,n in zip(names,start,sizes):
                    a,b=w+WARM,w+n
                    decision=labels[w:b-WARM]
                    if mode=='full':
                        small=net.probabilities(*(part[w:a+1] for part in q))
                        torch.testing.assert_close(small,p[w:a+1],atol=3.e-6,rtol=1.e-5)
                        torch.testing.assert_close(decide(small),decision[:1])
                        store[ds].setdefault('argmax',[]).append(p[a:b].argmax(-1).cpu().numpy())
                    store[ds].setdefault('prob_'+mode,[]).append(p[a:b].cpu().numpy())
                    store[ds].setdefault(mode,[]).append(decision.cpu().numpy())
        for ds,w,n in zip(names,start,sizes):
            a,b=w+WARM,w+n
            d=data[ds]
            z=store[ds]
            payload(root/'blind'/group/(ds+'.npz'),ids=d.ids[WARM:],dates=d.dates[WARM:],
                    clock=d.clock[WARM:],last=x[a:b,-1],rms=s[a:b],**z)
            for i,seed in enumerate(gd.SEEDS):
                r=z['rho'][i]
                rows.append(dict(group=group,ds=ds,n=len(r),seed=seed,mean=float(r.mean()),sd=float(r.std()),
                    low=float(r.min()),high=float(r.max()),cal_rho=constants[seed],
                    constant_fit=float(1+F.softplus(networks[i]['constant'].head.bias[-1]))))
        print(group,len(names),sum(sizes)-WARM*len(names),'locked candidates',round(monotonic()-t,1),flush=True)
    table(root/'rho.csv',rows)
    metadata(root/'panels.json',info)
    seal(root,'lock.json',t0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=OUT)
    p.add_argument('--physical',type=int,required=True,choices=list(gd.GPU))
    a=p.parse_args()
    run(a.root,a.physical)
