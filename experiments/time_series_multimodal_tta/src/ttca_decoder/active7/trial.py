"""Freeze model, comparisons and analysis before producing unlabelled historical decisions."""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import monotonic
import numpy as np
import acquire
from decision import guarded,rolling
from feeds import load
from memory import Memory, Settings
from protocol import (DEFAULT, HERE, TASKS, SEEDS, BLOCKS, seed_all, verify, read, write, sha, stamp, table)

CFG=Settings()
# The main comparison varies the policy for accessing the same menu and the final decision only.
POLICIES=('history','fixed','active','first','fixed2','all','value','unguided','random1',
          'shuffled','equal_count','no_embedding')
ARMS=('timecap','domain','domain_roll',*POLICIES,*(k+'_b' for k in POLICIES),
      'active_roll','active_unbounded','no_reader','no_reader_b','timecap_b','r_only_b')
PRIMARY=('active_b-timecap','active-fixed','active_b-fixed_b','fixed_b-fixed','active_b-active')
EXTRA=('active-history','active_b-history_b','active_b-domain','active_b-domain_roll',
       'active_b-active_roll','active_b-active_unbounded','active_b-all_b','active-all',
       'active_b-fixed2_b','active_b-shuffled_b','active_b-equal_count_b','active_b-value_b',
       'active_b-unguided_b','active_b-no_embedding_b','active_b-no_reader_b','active_b-r_only_b',
       'first-fixed','first-random1','first_b-fixed_b','first_b-random1_b',
       'active_b-first_b','active-value','active-unguided','active-shuffled',
       'active_b-timecap_b','active-timecap','timecap_b-timecap','history-timecap','all_b-timecap',
       'domain-timecap','active_b-no_reader','active_b-fixed','fixed-timecap','fixed_b-timecap')


def code():
    files=[HERE/(k+'.py') for k in ('protocol','decision','memory','feeds','acquire','trial','assess')]
    files+=[HERE.parent/(k+'.py') for k in ('bias_calendar','bound_data','unify_data')]
    return {f.name:sha(f) for f in files}


def register(out,reps):
    assert reps>=10000
    verify(out)
    p=out/'plans';receipt=read(p/'done.json')
    assert receipt['config']==sha(p/'config.json') and read(p/'config.json')['code']==acquire.code()
    assert read(p/'config.json')['settings']==asdict(CFG)
    assert all(receipt['files'][t]==sha(p/(t+'.json')) for t in TASKS)
    assert not (out/'predictions').exists() and not (out/'score').exists()
    write(out/'design.lock.json',dict(time=stamp(),code=code(),settings=asdict(CFG),seed=2026,seeds=SEEDS,
         preflight=sha(out/'preflight.json'),plans=sha(p/'done.json'),arms=ARMS,primary=PRIMARY,secondary=EXTRA,
         population=TASKS,reps=reps,blocks=BLOCKS,factors=[1,2,4],
         target='Paired delta in equal-task fixed-class Macro-F1 of active_b minus timecap, margin zero. '
                'Report individual declines and seven simultaneous lower bounds separately.',
         inference='Paired calendar-block resampling, family of five two-sided simultaneous intervals. '
                   'Exact McNemar on three-fit majority correct/incorrect. Historical development only.',
         protocol='Use frozen defaults without selecting on the 341 or 429 validation panels. '
                  'Original test, historical held-out outcomes and the later 534 not accessed.',
         fusion='Normalize the product of the kernel posterior and R, same for every factorial cell. '
                'The protected decision is always TimeCAP. Same prompts for all reader uses.',
         diagnostics='Shuffled within-task plan reassignment and matched lengths are post-policy interventions '
                     'and not deployable policies. Primary fixed policy reads one source. Also match exactly one read.'))


def check_lock(out):
    lock=read(out/'design.lock.json')
    assert lock['code']==code() and lock['settings']==asdict(CFG)
    assert lock['preflight']==sha(out/'preflight.json') and lock['plans']==sha(out/'plans/done.json')
    assert list(ARMS)==lock['arms'] and list(PRIMARY)==lock['primary']
    return lock


def policies(d,record):
    n=d.n-d.c
    np.testing.assert_array_equal(d.ids[d.c:],record['ids'])
    assert d.names==record['names']
    paths={k:[tuple(v) for v in items] for k,items in record['paths'].items()}
    a=paths['active'];fixed=tuple(record['fixed']);full=tuple(range(len(d.names)))
    rng=np.random.default_rng(2026)
    paths.update(history=[()]*n, fixed=[fixed[:1]]*n, fixed2=[fixed]*n, all=[full]*n,
        first=[v[:1] for v in a], shuffled=[a[j] for j in rng.permutation(n)],
        random1=[(int(x),) for x in rng.integers(0,len(full),n)],
        equal_count=[fixed[:len(v)] for v in a], no_embedding=a)
    assert set(paths)==set(POLICIES) and Counter(a)==Counter(paths['shuffled'])
    assert all(len(x)==len(y) for x,y in zip(a,paths['equal_count']))
    for k,seq in paths.items():
        assert len(seq)==n and all(len(set(v))==len(v) and set(v)<=set(full) for v in seq)
    return paths


def product(a,b):
    q=a*b
    return q/q.sum(1,keepdims=True)


def forecast(d,paths,seed,root):
    tic=monotonic()
    j=SEEDS.index(seed)
    query=np.arange(d.c,d.n)
    model=Memory(d,d.m,seed,CFG)
    warm=model.posterior(np.arange(d.m,d.c))
    r=d.r[j];reference=r.argmax(1)
    q=d.q[j,d.c:]
    pred=dict(timecap=reference,domain=q.argmax(1),domain_roll=rolling(q,d.q[j,d.m:d.c],CFG.history))
    prob={'timecap':r,'domain':q};trace={}
    def decide(tag,z,ref=reference,limit=True):
        pred[tag],trace[tag]=guarded(z,ref,warm,CFG,2026,unconstrained=not limit)
    for name in POLICIES:
        public=model.issue(query,paths[name],text=name!='no_embedding')
        p=product(public,r)
        prob[name]=p
        pred[name]=p.argmax(1)
        decide(name+'_b',p)
        if name=='active':
            prob['no_reader']=public
            pred['no_reader']=public.argmax(1)
            decide('no_reader_b',public,public.argmax(1))
            decide('active_unbounded',p,limit=False)
            pred['active_roll']=rolling(p,warm,CFG.history)
    # B directly on R uses the same unlabelled history bank as the main method.
    decide('timecap_b',r)
    pred['r_only_b'],trace['r_only_b']=guarded(r,reference,r[:0],CFG,2026)
    assert set(pred)==set(ARMS)
    for a in pred.values():assert a.shape==(len(query),) and np.isin(a,np.arange(d.k)).all()
    stem=root/f's{seed}'
    w=stem.with_suffix('.npz')
    model.snapshot(w)
    path=root/(stem.name+'_issued.npz')
    with path.open('xb') as f:
        np.savez_compressed(f,ids=d.ids[query],dates=d.dates[query],classes=d.k,
                actions=np.stack([pred[k] for k in ARMS]),**{'p_'+k:v for k,v in prob.items()},
                **{'audit_'+k:v for k,v in trace.items()})
    return dict(model=sha(w),issued=sha(path),seed=seed,seconds=monotonic()-tic,training_rows=d.m)


def run(out,reps):
    tic=monotonic();seed_all()
    if not (out/'design.lock.json').exists():register(out,reps)
    lock=check_lock(out)
    assert lock['reps']==reps and not (out/'predictions.lock.json').exists() and not (out/'score').exists()
    tasks=verify(out); records={}; usage=[]
    for t in TASKS:
        d=load(t,tasks[t])
        f=out/'plans'/(t+'.json')
        assert sha(f)==read(out/'plans/done.json')['files'][t]
        record=read(f)
        masks=policies(d,record)
        root=out/'predictions'/t/'prior-10_pca-8_h64_w512_a30'
        root.mkdir(parents=True,exist_ok=True)
        trials=[]
        for seed in SEEDS:
            path=root/f's{seed}.json'
            if not path.exists():write(path,forecast(d,masks,seed,root))
            trial=read(path)
            assert sha(path.with_suffix('.npz'))==trial['model']
            assert sha(root/f's{seed}_issued.npz')==trial['issued']
            trials.append(trial)
        records[t]=dict(files=trials,subdir=str(root.relative_to(out)),ids=tasks[t]['ids'])
        for name,plans in masks.items():
            usage.append(dict(task=t,policy=name,n=len(plans),reads=sum(map(len,plans)),
                first_sources=len(set(p[:1] for p in plans)),plans=len(set(plans)),
                second=sum(len(v)>1 for v in plans),different_from_value=sum(a!=b for a,b in zip(plans,masks['value'])),
                first_counts=[sum(v[:1]==(i,) for v in plans) for i in range(len(d.names))]))
        print(t,d.n-d.c,'issued',len(trials),len(ARMS),round(monotonic()-tic,1),flush=True)
    table(out/'access.csv',usage)
    write(out/'predictions.lock.json',dict(time=stamp(),seconds=monotonic()-tic,files=records,
          access=sha(out/'access.csv'),design=sha(out/'design.lock.json'),target_labels_read=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DEFAULT)
    parser.add_argument('--reps',type=int,default=20000)
    run(**vars(parser.parse_args()))
