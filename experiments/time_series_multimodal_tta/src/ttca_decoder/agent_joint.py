"""Frozen agent-source choice x decoder. Descriptive replay on historical training indices only."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from time import monotonic
import numpy as np
import torch

from law_all import (gd, device, verify, seal, table, metadata, payload, SEEDS, H, SHORT, WIDE,
                     DEST as PREVIOUS, OUTPUT, inputs, train_labels, index, queries, decide, weights)
from unify_data import SRC
from unify_queries import physical
from paper_evidence import sources, align
from unify_score import majority
from ground_score import evaluate
from unify_stats import paired
from law_stats import _columns

DEST=PREVIOUS.parent/'timecap_agent_joint_m3_d48_lr-2e3_bs512_i1800_s2022-26'
ARMS=('manual_flat','agent_flat','manual_joint','agent_joint')
PAIRS=[('agent_joint','manual_joint'),('agent_joint','agent_flat'),('agent_joint','manual_flat'),
       ('agent_flat','manual_flat'),('manual_joint','manual_flat')]
CODE=['agent_joint','law_all','paper_evidence','unify_queries','unify_model','unify_data',
      'unify_freeze','unify_score','law_stats','ground_score','unify_stats']


def plan():
    return dict(arms=list(ARMS),pairs=[list(pair) for pair in PAIRS],
        seeds=list(SEEDS),split_seed=2026,blocks=SHORT,long=WIDE,reps=5000,
        split='Original train suffix, last third. Descriptive, prior source planning used train coverage.',
        target='Seven equal-weight tasks. Agent plan vs locked manual plan using same time checks. No re-fit.',
        decision='Same 64 preceding posteriors and macro-F1 decision rule. Same models for both plans.',
        source=verify(OUTPUT,'train_lock.json'),prior=verify(PREVIOUS,'lock.json'),
        plans={f'{kind}/{ds}':gd.sha(SRC/kind/ds/'plan.json') for kind in ('agent','manual') for ds in gd.DS},
        code={k:gd.sha(gd.HERE/(k+'.py')) for k in CODE})


def weather_query(src,dates,dev):
    # Both source lists use the same per-slot fallback and missing-report convention.
    cycles={}
    for spec,frame in src:
        if spec['tool']=='mos':
            f=frame.set_index('date').reindex(dates)
            cycles[spec['cycle']]=f[['p1','p2','p3','p4']].astype(float).to_numpy()/100
    a=np.where(np.isfinite(cycles[18]),cycles[18],cycles[12])
    valid=torch.as_tensor(np.isfinite(a),device=dev)
    p=torch.as_tensor(np.nan_to_num(a),dtype=torch.float32,device=dev).clamp(.005,.995)
    center=torch.where(valid,torch.special.ndtri(p),torch.full_like(p,-8.))
    center[~valid.any(1),0]=0
    return physical(None,0*center[:,:1],center,torch.ones_like(p))


def features(d,ix,dev,kind):
    src=sources(SRC/kind,d.ds)
    evidence=align(d,SRC/kind)
    assert (evidence.issued[evidence.ok]<=np.broadcast_to(evidence.cut[:,None],evidence.ok.shape)[evidence.ok]).all()
    if d.group=='weather':
        q=weather_query(src,d.dates[ix[0]-H:ix[-1]+1],dev)
    else:
        child=SimpleNamespace(**{**vars(d),'pivot':evidence.p,'events':evidence.events,'ok':evidence.ok,
                                 'issued':evidence.issued,'cut':evidence.cut})
        q=queries(child,'seven',ix,dev)[0]
    return q,','.join(dict.fromkeys(r['code'] for r,_ in src))


@torch.inference_mode()
def freeze(out,physical_id):
    tic=monotonic()
    dev=device(physical_id)  # physical 0,1,2,3 -> logical 2,3,0,1 before visibility filtering
    torch.manual_seed(2026)
    np.random.seed(2026)
    spec=plan()
    old=gd.read(PREVIOUS/'plan.json')
    for key,h in old['code'].items():
        assert gd.sha(gd.HERE/(key+'.py'))==h
    out.mkdir(parents=True)
    metadata(out/'protocol.json',dict(**spec,physical=physical_id,logical=gd.GPU[physical_id],
                                       gpu=torch.cuda.get_device_name()))
    nets={k:[weights(OUTPUT,k,seed,dev) for seed in SEEDS] for k in ('flat','law')}
    records=[]
    for ds in gd.DS:
        tick=monotonic()
        d=inputs(ds)
        ix=index(d,'seven')
        qm,human=features(d,ix,dev,'manual')
        qa,auto=features(d,ix,dev,'agent')
        orig=queries(d,'seven',ix,dev)[0]
        for x,y in zip(qa,orig):
            torch.testing.assert_close(x,y,atol=1.e-6,rtol=0)
        assert torch.equal(qm.h,qa.h) and torch.equal(qm.mask,qa.mask)
        active=(qm.cuts!=qa.cuts).flatten(1).any(1)
        data=dict(ids=d.ids[ix],dates=d.dates[ix],ix=ix)
        for k,q in zip(ARMS,[qm,qa,qm,qa]):
            p=[]; labels=[]
            for net in nets['flat' if k.endswith('flat') else 'law']:
                prob=net.probabilities(*q)
                y=decide(prob,H)
                torch.testing.assert_close(y[:1],decide(prob[:H+1],H))
                p.append(prob[H:].cpu().numpy())
                labels.append(y.cpu().numpy())
            data[k]=np.stack(labels)
            data['p_'+k]=np.stack(p)
        with np.load(PREVIOUS/'blind/seven'/(ds+'.npz'),allow_pickle=False) as ref:
            for k,other in [('ids','ids'),('dates','stamp'),('ix','ix'),('agent_joint','full'),('agent_flat','flat')]:
                np.testing.assert_array_equal(data[k],ref[other])
            for k,other in [('agent_joint','full'),('agent_flat','flat')]:
                np.testing.assert_allclose(data['p_'+k],ref['prob_'+other],atol=1.e-6,rtol=0)
        if not active.any():
            for suffix in ('flat','joint'):
                np.testing.assert_array_equal(data['p_agent_'+suffix],data['p_manual_'+suffix])
        payload(out/'blind'/(ds+'.npz'),**data)
        records.append(dict(ds=ds,n=len(ix),first=d.dates[ix[0]],last=d.dates[ix[-1]],manual=human,agent=auto,
                            changed_queries=int(active[H:].sum()),warm_changes=int(active[:H].sum()),
                            seconds=monotonic()-tick))
        print(ds,len(ix),int(active[H:].sum()),flush=True)
    table(out/'coverage.csv',records)
    seal(out,'lock.json',tic)


def report(tasks,out,blocks):
    votes={ds:{k:majority(v,t['n_classes']) for k,v in t['pred'].items()} for ds,t in tasks.items()}
    hard=evaluate(tasks,PAIRS,blocks,5000,2026,SEEDS,votes)
    soft=paired(tasks,PAIRS,blocks,5000,2026)
    assert hard['config']['groups']==soft['config']['groups']
    scores,deltas=[],[]
    for ds in hard['scores']:
        keys=tasks.keys() if ds=='equal7' else [ds]
        n=sum(len(tasks[k]['ids']) for k in keys)
        for name in ARMS:
            item={**hard['scores'][ds][name],**soft['scores'][ds][name]}
            scores.append(dict(ds=ds,arm=name,n=n,**_columns(item,False)))
        for a,b in PAIRS:
            tag=a+'-'+b
            flips=sum(int((votes[k][a]!=votes[k][b]).sum()) for k in keys)
            cnt=hard['pairs']['pooled' if ds=='equal7' else ds][tag]['mcnemar']['primary']
            assert cnt['corrected']+cnt['hurt']<=flips
            item={**hard['pairs'][ds][tag],**soft['pairs'][ds][tag]}
            deltas.append(dict(ds=ds,new=a,reference=b,n=n,flip_majority=flips,**cnt,**_columns(item,True)))
    out.mkdir()
    table(out/'scores.csv',scores)
    table(out/'pairs.csv',deltas)
    metadata(out/'categorical.json',hard)
    metadata(out/'probability.json',soft)


def score(out,check_only):
    tic=monotonic()
    lock=verify(out,'lock.json')
    reg=gd.read(out/'protocol.json')
    for k,v in plan().items():
        assert reg[k]==v,k
    tasks={}
    for ds in gd.DS:
        d=inputs(ds)
        ix=index(d,'seven')
        assert ix[-1]<d.val[0]
        with np.load(out/'blind'/(ds+'.npz'),allow_pickle=False) as data:
            np.testing.assert_array_equal(data['ix'],ix)
            np.testing.assert_array_equal(data['ids'],d.ids[ix])
            np.testing.assert_array_equal(data['dates'],d.dates[ix])
            pred={a:data[a] for a in ARMS}
            prob={a:data['p_'+a] for a in ARMS}
            for arm in ARMS:
                y,p=pred[arm],prob[arm]
                assert y.shape==(3,len(ix)) and np.isin(y,np.arange(d.k)).all()
                assert p.shape==(3,len(ix),d.k) and p.min()>=0 and p.max()<=1
                np.testing.assert_allclose(p.sum(-1),1.,atol=1.e-6,rtol=0.)
            tasks[ds]=dict(group=d.group,ids=d.ids[ix],dates=d.dates[ix],n_classes=d.k,pred=pred,prob=prob,ix=ix)
    if check_only:
        print('locked',len(tasks),sum(len(t['ids']) for t in tasks.values()))
        return
    folder=out/'evaluation'
    folder.mkdir()
    metadata(folder/'start.json',dict(lock=lock,code=gd.sha(__file__)))
    for ds,t in tasks.items():
        t['y']=train_labels(ds)[t.pop('ix')]
    report(tasks,folder/'seven',SHORT)
    report(tasks,folder/'seven_long',WIDE)
    seal(folder,'receipt.json',tic)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['freeze','check','score'])
    p.add_argument('--dest',type=Path,default=DEST)
    p.add_argument('--physical',type=int,choices=list(gd.GPU))
    a=p.parse_args()
    if a.stage=='freeze':
        if a.physical is None:
            p.error('physical GPU required')
        freeze(a.dest,a.physical)
    else:
        score(a.dest,a.stage=='check')
