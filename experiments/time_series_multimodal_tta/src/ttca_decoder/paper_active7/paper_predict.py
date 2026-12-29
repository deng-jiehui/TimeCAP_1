"""Issue all arms on the same targets without loading any endpoint outcome."""
import argparse
import copy
from pathlib import Path
import numpy as np
from scipy.special import softmax
from paper_common import (TASKS, SEEDS, GT, MT, DEFAULT, H, sha, history, read, write, seed_all, stamp, digest,
                          bundle, table, monotonic)
from paper_train import RAW,JOBS
from paper_release import prepared, reader, TRACKS
from domain_control import recorded
from agent_plan import load_paths, LEGACY, VERSION, RULES, V1
from density import Density, combine
from marginal import revision
from decision import guarded, rolling
from trial import product
from memory import Memory

POLICIES=('history','fixed','fixed2','active','all','value','unguided','first','blind_second',
          'equal_count','random1','shuffled','no_embedding','verified')
ARMS=('timecap','encoder','timecap_b','history','history_b','fixed','fixed_b','active','full',
      'fixed2','fixed2_b','all','all_b','value','value_b','unguided','unguided_b',
      'first','first_b','equal_count_b','shuffled_b','random1_b','no_embedding_b','blind_second_b',
      'verified_b','no_reader','no_reader_b','active_roll','unbounded','realized','v1_guard',
      'external','external_roll','legacy_fixed','legacy_fixed_b','legacy_active','legacy_full',
      'domain','domain_roll')
RAW_ARMS=('timecap','encoder','fixed','fixed_b','active','full','unguided_b','value_b','legacy_full')
LOCAL_EXTRA=('archived_timecap',)
TRACE=('fixed_b','full','fixed2_b','timecap_b','legacy_full')
PAIRS=('full-timecap','active-fixed','full-fixed_b','fixed_b-fixed','full-active')
AUX=tuple('full-'+a for a in ARMS if a!='full' and 'full-'+a not in PAIRS)+(
      'active-timecap','all-timecap','domain-timecap','domain_roll-timecap','history-timecap',
      'legacy_full-timecap','legacy_active-legacy_fixed','legacy_full-legacy_active',
      'first-fixed','first_b-fixed_b','first_b-random1_b','active-unguided','active-value',
      'active-fixed2','active-all','active-history','active-no_reader','timecap_b-timecap',
      'fixed-timecap','fixed_b-timecap','active_roll-active')
assert len(ARMS)==len(set(ARMS)) and len(PAIRS+AUX)==len(set(PAIRS+AUX))
assert all(s in ARMS for pair in PAIRS+AUX for s in pair.split('-'))


def order(d,track):
    if d.native:
        return RAW_ARMS
    return ARMS+(LOCAL_EXTRA if track=='local' else ())


def all_external(d,seed,query):
    """All tools with the required origin and unit conversion, no history channels or reader."""
    z=copy.copy(d)
    z.h=np.zeros_like(d.h)
    z.x=np.zeros_like(d.x)
    model=Density(z,d.m,seed,RULES)
    ix=np.arange(d.m,d.n)
    uniform=tuple(range(len(d.tools)))
    r=model.posterior(ix,uniform,False)
    assert len(query)==d.n-d.c
    return r[-len(query):],r[:-len(query)]


def frozen_local(d):
    t=d.ds
    with history(t) as f:
        a=read(H/'preflight.json')['tasks'][t]['original_weight']
        z=f['logits'][:,d.c-d.m:].astype(float)
        llm=np.eye(d.k)[f['votes'][:,d.c-d.m:]]
        result=softmax((1.-a)*z+a*llm,axis=2)
        np.testing.assert_array_equal(result.argmax(2),f['original'])
    return result


def single(d,i,seed,plan,legacy,ref,domain,track,model_dir=None):
    tic=monotonic()
    acts,probs,traces={},{},{}
    k=d.k
    r=ref.r[i]
    choice=r.argmax(1)
    rows=np.arange(d.c,d.n)
    warm_idx=np.arange(d.m,d.c)
    arms=order(d,track)
    assert len(rows)==len(r)
    model=Density(d,d.m,seed,RULES)
    warm=model.posterior(warm_idx)
    def save(a,p,decision=None,trace=None):
        if a not in arms:
            return
        assert a not in acts and p.shape==(len(r),k)
        acts[a]=p.argmax(1) if decision is None else decision
        probs[a]=p
        if trace is not None and a in TRACE:
            traces[a]=trace
    def revise(a,p,base=choice,mode='conditional'):
        if a in arms:
            save(a,p,*revision(p,base,warm,RULES,2026,mode))
    save('timecap',r)
    save('encoder',ref.encoder[i])
    revise('timecap_b',r)
    for name in POLICIES:
        b='full' if name=='active' else name+'_b'
        if name not in arms and b not in arms:
            continue
        q=model.issue(rows,plan[name],text=(name!='no_embedding'))
        p=combine(q,r)
        save(name,p)
        revise(b,p)
        if name=='active':
            save('no_reader',q)
            if d.native:
                continue
            revise('no_reader_b',q,q.argmax(1))
            save('active_roll',p,rolling(p,warm,RULES.history))
            revise('unbounded',p,mode='unconstrained')
            revise('realized',p,mode='realized')
            save('v1_guard',p,*guarded(p,choice,warm,RULES,2026))
    old=Memory(d,d.m,seed,V1)
    old_warm=old.posterior(warm_idx)
    for name in ('fixed','active'):
        key='legacy_full' if name=='active' else 'legacy_fixed_b'
        if key in arms:
            q=old.issue(rows,legacy[name])
            p=product(q,r)
            save('legacy_'+name,p)
            save(key,p,*guarded(p,choice,old_warm,V1,2026))
    if not d.native:
        e,h=all_external(d,seed,rows)
        save('external',e)
        save('external_roll',e,rolling(e,h,RULES.history))
        q,act=domain
        save('domain',q[i])
        save('domain_roll',q[i],act[i])
        if track=='local':
            save('archived_timecap',frozen_local(d)[i])
    if model_dir:
        model_dir.mkdir(exist_ok=True,parents=True)
        model.snapshot(model_dir/f'memory_df5_prec10_s{seed}.npz')
        old.snapshot(model_dir/f'legacy_prec10_s{seed}.npz')
    assert set(acts)==set(probs)==set(arms)
    assert all(np.isin(v,np.arange(k)).all() and v.shape==(len(rows),) for v in acts.values())
    p=np.stack([probs[a] for a in arms])
    assert np.isfinite(p).all() and (p>=0).all()
    np.testing.assert_allclose(p.sum(-1),1.,rtol=0.,atol=1.e-9)
    np.testing.assert_array_equal(probs['full'],probs['active'])
    return np.stack([acts[a] for a in arms]),p,traces,monotonic()-tic


def produce(out,d,track,ref,seq,leg,domain):
    tic=monotonic()
    seeds=GT if track!='local' else SEEDS
    tag=RAW if d.native else d.ds
    folder=out/'predictions'/track/tag
    folder.mkdir(exist_ok=True,parents=True)
    stem=folder/'issued.npz'
    rec=stem.with_suffix('.json')
    if rec.exists():
        info=read(rec)
        assert info['predictions']==sha(stem) and info['design']==sha(out/'design.json')
        return info
    rows=[single(d,i,s,seq,leg,ref,domain,track,folder/'models') for i,s in enumerate(seeds)]
    acts,ps,traces,times=zip(*rows)
    p=np.stack(ps,axis=1)
    pred=np.stack(acts,axis=1)
    arms=order(d,track)
    assert pred.shape==(len(arms),len(seeds),d.n-d.c)
    aux={'trace_'+a:np.stack([x[a] for x in traces]) for a in traces[0]}
    main=arms.index('full')
    np.testing.assert_array_equal(aux['trace_full'][:,:,0],pred[main])
    assert (aux['trace_full'][:,:,4]<=RULES.alpha+1.e-10).all()
    output=bundle(stem,arms=arms,seeds=seeds,ids=d.ids[d.c:],dates=d.dates[d.c:],
                  predict=pred,prob=p,reader_votes=ref.votes,**aux)
    record=dict(track=track,task=tag,time=stamp(),design=sha(out/'design.json'),predictions=output,
          models={f.name:sha(f) for f in (folder/'models').glob('*.npz')},total=monotonic()-tic,
          seconds_per_fit=times,summary_hash=digest(d.texts),reader_hash=digest(ref.votes),
          ordered_ids=digest(d.ids[d.c:]),actions={a:digest(pred[j]) for j,a in enumerate(arms)},
          prob={a:digest(p[j]) for j,a in enumerate(arms)})
    write(rec,record)
    print('sealed',track,tag,pred.shape,round(record['total'],1),'s',flush=True)
    return record


def run(out):
    from paper_lock import verify_design
    verify_design(out)
    assert not (out/'seal.json').exists()
    seed_all()
    tic=monotonic()
    elapsed=[]
    for track in TRACKS:
        group='local' if track=='local' else 'public'
        for task in (TASKS if track=='local' else JOBS):
            d=prepared(task,out,group=='public')
            paths,old=[load_paths(d,out,group,v) for v in (VERSION,LEGACY)]
            ref=reader(d,out,track)
            q=None if d.native else recorded(out,track,d)
            rec=produce(out,d,track,ref,paths,old,q)
            elapsed.append(dict(task=task,track=track,total=rec['total'],fit_seconds=rec['seconds_per_fit']))
    table(out/'predictions'/'timing.csv',elapsed)
    write(out/'predictions'/'complete.json',dict(time=stamp(),seconds=monotonic()-tic,
          readers=sha(out/'reader_preflight.json'),access=sha(out/'plans/complete.json'),
          domain=sha(out/'domain/index.json'),design=sha(out/'design.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT)
    run(p.parse_args().out)
