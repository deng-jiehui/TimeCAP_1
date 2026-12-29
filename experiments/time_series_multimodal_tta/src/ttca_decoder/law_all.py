"""One descriptive replay on earlier target histories for every frozen decoder.

No new fitting or use of test/select targets. New forecasts for all panels are
locked together. Original test tables are imported separately, unchanged.
"""
import argparse
from pathlib import Path
from time import monotonic


import numpy as np
import torch
from threadpoolctl import threadpool_limits

import unify_external as ext
import unify_replication as rep
from unify_data import inputs, train_labels
from unify_freeze import payload, BLOCKS, SEEDS, H, seal
from unify_horizon import GRID
from unify_queries import query, Query
from unify_model import increments, normal, decide
from unify_score import LONG
from law_train import (gd, OUT, OUTPUT, MODES, STORED, device, pack, sources, verify,
                       load_model, metadata, table, weights)
from law_predict import PRIMARY, calibration_rho, same_margins
from law_all_stats import analyse

DEST = OUT.parent/'timecap_law_all_m3_d48_lr-2e3_bs512_i1800_s2022-26'
EXTRA = ('fixed', 'independent', 'nested_infer', 'init', 'stale')
SOFT = ('full', *PRIMARY, *EXTRA)
ALL = (*SOFT, 'argmax')
PANELS = ('seven', 'external', 'peak', 'air', 'fx')
SHORT = {**BLOCKS, **rep.BLOCKS}
WIDE = {**LONG, **rep.LONG}
CODE = ('law_all','law_all_stats','law_stats','unify_score','law_train','law_predict','unify_freeze','unify_sources',
        'unify_queries','unify_model','unify_data','unify_external','unify_replication',
        'unify_horizon','unify_stats','unify_train','ground_baseline','ground_score')


def plan(root):
    return dict(seeds=list(SEEDS),split_seed=2026,source_training=verify(OUTPUT,'train_lock.json'),
        controls=verify(root,'train_lock.json'),panels=list(PANELS),arms=list(ALL),blocks=SHORT,long=WIDE,
        previous=gd.sha(OUTPUT/'tables/verified.json'),rho='source calibration, equal fields',
        training='Frozen power and bicycle weights only. No training or selection on target histories.',
        period='Descriptive only. Last third of chronological train portion. First 64 older predictions for context.',
        empirical='Local sliding subpaths vs each standardized boundary. No-history fallback uses source calibration trajectories.',
        primary='Report all 17 previous controls, plus 5 archival controls. Macro F1, competition rank per task and equal mean.',
        tests='5000 paired calendar draws. Exact McNemar on majority. No selection, no threshold tests.',
        code={k:gd.sha(gd.HERE/(k+'.py')) for k in CODE})


def records(panel, frames):
    if panel == 'seven':
        return {ds:inputs(ds) for ds in gd.DS}
    if panel in ('external','peak'):
        tasks = {}
        for ds in (ext.names if panel=='external' else ext.names[:2]):
            d=ext.windows(ds)
            d.group = 'ett' if ds.startswith('ETT') else ds
            tasks[ds]=d
        return tasks
    tasks={}
    for ds in frames[panel]:
        d=rep.windows(frames,panel,ds)
        d.group=panel
        d.tr=np.arange(d.info['tr'])
        tasks[ds]=d
    return tasks


def index(d,panel):
    # Use the entire last third of train. Last three origins are invalid for four-step targets.
    n=len(d.tr)
    ix=d.tr[2*n//3:n-(3 if panel=='peak' else 0)]
    assert ix[0]>H and np.all(np.diff(ix)==1)
    assert d.dates[ix[0]-H-1]>'2012-06-01'
    assert ix[-1]+(3 if panel=='peak' else 0)==d.tr[-1]<d.test[0]
    return ix


def queries(d,panel,ix,dev):
    take=slice(ix[0]-H-1,ix[-1]+1)
    if panel=='seven':
        q=query(d,dev).slice(take)
    else:
        x=torch.as_tensor(d.x[take],device=dev,dtype=torch.float32)
        h,s=increments(x)
        k=4 if panel=='peak' else 1
        b=h.new_tensor(GRID if k==4 else [-.5,.5])[:,None]/torch.arange(1,k+1,device=dev).sqrt()
        q=Query(h,torch.ones_like(s),b.expand(len(h),-1,-1))
    assert len(q.h)==len(ix)+H+1 and (q.cuts.diff(dim=1)>0).all()
    return q.slice(slice(1,None)),q.slice(slice(None,-1))


def empirical(q,cal_paths=None):
    """Generalize the old 3-bin empirical control to K ordered physical boundaries."""
    h,mask,c=q
    k=c.size(2)
    if bool(mask.all()):
        windows=h.unfold(1,k,1)
        paths=(windows@torch.ones(k,k,device=h.device).triu())/torch.arange(1,k+1,device=h.device).sqrt()
    else:
        assert not mask.any() and cal_paths is not None
        paths=cal_paths[None,:,:k].expand(len(h),-1,-1)
    def pool(p,b):
        # For each upper limit the event fails if any slot exceeds its own boundary.
        label=(p[:,:,None,:]>b[:,None]).any(-1).sum(-1)
        count=(label[...,None]==torch.arange(b.size(1)+1,device=h.device)).float().sum(1)
        return (count+.5)/(p.size(1)+.5*count.size(1))
    return torch.cat([pool(p,b) for p,b in zip(paths.split(64),c.split(64))])


@torch.inference_mode()
def forecasts(q,stale,banks,cal_paths):
    obs={}
    baseline=empirical(q,cal_paths)
    for nets,rho in banks:
        model=nets['full']
        probs={name:net.probabilities(*q) for name,net in nets.items()}
        probs.update(fixed=normal(q.cuts),stale=model.probabilities(*stale),empirical=baseline,
                     independent=model.probabilities(*q,pooling='independent'),
                     nested_infer=model.probabilities(*q,pooling='nested'),
                     freeze_rho=same_margins(model,q,rho))
        if q.cuts.shape[2]==1:
            for k in ('independent','nested_infer','freeze_rho'):
                torch.testing.assert_close(probs[k],probs['full'],rtol=0,atol=1.e-6)
                # Identical by definition in one dimension. Avoid floating point tie changes.
                probs[k]=probs['full']
        assert set(probs)==set(SOFT)
        for name,p in probs.items():
            assert torch.isfinite(p).all() and p.min()>=0 and p.max()<=1
            torch.testing.assert_close(p.sum(1),torch.ones_like(p[:,0]),atol=1e-6,rtol=0.)
            obs.setdefault('prob_'+name,[]).append(p[H:].cpu().numpy())
            y=decide(p,H)
            torch.testing.assert_close(y[:1],decide(p[:H+1],H))
            obs.setdefault(name,[]).append(y.cpu().numpy())
        obs.setdefault('argmax',[]).append(probs['full'][H:].argmax(-1).cpu().numpy())
    return obs


@torch.inference_mode()
def freeze(root,dest,physical):
    start=monotonic()
    dev=device(physical)
    torch.manual_seed(2026)
    np.random.seed(2026)
    spec=plan(root)
    assert gd.read(root/'training.json')['code']==spec['code']['law_train']
    for k,v in gd.read(root/'protocol.json')['code'].items():
        assert gd.sha(gd.HERE/(k+'.py'))==v
    dest.mkdir(parents=True)
    metadata(dest/'plan.json',dict(**spec,physical=physical,logical=gd.GPU[physical],
                                    gpu=torch.cuda.get_device_name()))
    cal=pack([s.cal for s in sources().values()],dev)
    banks=[]
    for seed in SEEDS:
        nets={k:load_model(root,k,seed,dev) for k in (*MODES,*STORED)}
        for k,v in weights(OUTPUT,'law',seed,dev).state_dict().items():
            assert torch.equal(v,nets['full'].state_dict()[k])
        torch.manual_seed(seed)
        nets['init']=weights(OUTPUT,'init',seed,dev)
        banks.append((nets,float(calibration_rho(nets['full'],cal))))
    frames=rep.sources()
    rows=[]
    for panel in PANELS:
        for ds,d in records(panel,frames).items():
            tic=monotonic()
            ix=index(d,panel)
            q,old=queries(d,panel,ix,dev)
            obs=forecasts(q,old,banks,cal[0][:,16:])
            clock=getattr(d,'clock',d.dates)[ix]
            payload(dest/'blind'/panel/(ds+'.npz'),ids=d.ids[ix],stamp=d.dates[ix],clock=clock,ix=ix,**obs)
            rows.append(dict(panel=panel,ds=ds,group=d.group,n=len(ix),train_size=len(d.tr),
                start=str(d.dates[ix[0]]),end=str(d.dates[ix[-1]]),last_target=str(d.dates[d.tr[-1]]),
                history=int(q.mask[H:].sum()),slots=q.cuts.size(2),classes=q.cuts.size(1)+1,
                seconds=round(monotonic()-tic,3)))
            print(panel,ds,len(ix),rows[-1]['seconds'],flush=True)
    table(dest/'windows.csv',rows)
    seal(dest,'lock.json',start)


def read_blind(dest,panel,ds,d):
    ix=index(d,panel)
    with np.load(dest/'blind'/panel/(ds+'.npz'),allow_pickle=False) as f:
        np.testing.assert_array_equal(f['ix'],ix)
        for name,x in [('ids',d.ids),('stamp',d.dates),('clock',getattr(d,'clock',d.dates))]:
            np.testing.assert_array_equal(f[name],x[ix])
        assert len(set(f['ids']))==len(ix)
        y={k:f[k] for k in ALL}
        p={k:f['prob_'+k] for k in SOFT}
        k=p['full'].shape[-1]
        assert k==getattr(d,'k',8 if panel=='peak' else 3)
        for v in y.values():
            assert v.shape==(3,len(ix)) and np.isin(v,np.arange(k)).all()
        for v in p.values():
            assert v.shape==(3,len(ix),k) and np.isfinite(v).all() and v.min()>=0 and v.max()<=1
            np.testing.assert_allclose(v.sum(-1),1.,rtol=0.,atol=1.e-6)
        return dict(group=d.group,n_classes=k,ids=f['ids'],dates=f['clock'],stamp=f['stamp'],pred=y,prob=p)


def labels(panel,ds,d,frames):
    ix=index(d,panel)
    if panel=='seven':
        return train_labels(ds)[ix]
    if panel in ('external','peak'):
        rows,_,loc,tr,_,_=ext._calendar(ds)
        np.testing.assert_array_equal(tr,d.tr)
        steps=4 if panel=='peak' else 1
        pos=loc[ix,None]+np.arange(steps)
        assert pos.max()<=loc[tr[-1]]
        future=ext._read(rows,pos).max(axis=1)
    else:
        future=frames[panel][ds].to_numpy(float)[d.clock[ix]]
    x=d.x[ix,-17:]
    rms=np.maximum(1.e-6,np.sqrt(np.square(np.diff(x,axis=1)).mean(1)))
    assert np.isfinite(future).all()
    threshold=np.asarray(GRID if panel=='peak' else [-.5,.5])
    return ((future-x[:,-1])[:,None]>rms[:,None]*threshold).sum(1)


def score(root,dest,dry):
    start=monotonic()
    lock=verify(dest,'lock.json')
    protocol=gd.read(dest/'plan.json')
    for k,v in plan(root).items():
        assert protocol[k]==v,k
    frames=rep.sources()
    inputs_by_panel={k:records(k,frames) for k in PANELS}
    data={k:{ds:read_blind(dest,k,ds,d) for ds,d in tasks.items()} for k,tasks in inputs_by_panel.items()}
    if dry:
        print('verified',[(k,len(t),sum(len(s['ids']) for s in t.values())) for k,t in data.items()])
        return
    out=dest/'evaluation'
    out.mkdir()
    metadata(out/'start.json',dict(lock=lock,code=gd.sha(__file__)))
    for panel,tasks in data.items():
        for ds,t in tasks.items():
            t['y']=labels(panel,ds,inputs_by_panel[panel][ds],frames)
        for key,blocks in [(panel,SHORT),(panel+'_long',WIDE)]:
            analyse(tasks,ALL,blocks,out/key)
            print(key,'complete',round(monotonic()-start,1),flush=True)
    seal(out,'receipt.json',start)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze','check','score'])
    parser.add_argument('--root',type=Path,default=OUT)
    parser.add_argument('--dest',type=Path,default=DEST)
    parser.add_argument('--physical',type=int,choices=list(gd.GPU))
    args=parser.parse_args()
    with threadpool_limits(1):
        if args.stage=='freeze':
            if args.physical is None:
                parser.error('Pass a physical GPU ID for freeze')
            freeze(args.root,args.dest,args.physical)
        else:
            score(args.root,args.dest,args.stage=='check')
