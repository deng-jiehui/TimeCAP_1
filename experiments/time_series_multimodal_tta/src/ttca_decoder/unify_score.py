"""One-shot paired replay. Require all numeric and DeepSeek receipts before targets."""
import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.stats import binomtest
from unify_freeze import ARMS,EXTRA,OUTPUT,verify,ext,gd,SEEDS,BLOCKS,table,metadata,seal
from unify_data import ASOF
from asof_score import read,PRIOR
from ground_score import evaluate,METRICS
from unify_stats import paired,METRICS as SOFT
from delay_stats import _check

LLM = ('single','assisted')
OLD = ('timecap','specialized')
LONG = {k:(168 if k=='ett' else 4*v) for k,v in BLOCKS.items()}


def prepare(root):
    numeric = verify(root,'lock.json')
    llm = verify(root/'llm','lock.json')
    assert gd.read(root/'llm/lock.json')['numeric_lock']==numeric
    plan = gd.read(root/'protocol.json')
    assert plan['block']==BLOCKS and list(SEEDS)==plan['seeds'] and plan['repeats']==5000
    for name,h in plan['code'].items():
        assert gd.sha(gd.HERE/name)==h,name
    snap = gd.read(PRIOR/'truth.json')
    assert snap['lock']==gd.sha(PRIOR/'lock.json') and snap['targets']==gd.sha(PRIOR/'truth.npz')
    # Prior read() checks the archives and IDs but never opens the truth file.
    old = read(ASOF)['author']
    main,other={},{}
    for ds in (*gd.DS,*ext.names):
        seven = ds in gd.DS
        with np.load(root/'blind'/(ds+'.npz')) as f:
            ids,dates,clock = f['ids'],f['dates'],f['clock']
            p = {k:f[k] for k in (*ARMS,'argmax','fixed_max')}
            prob = {k:f['prob' if k=='unified' else 'prob_'+k] for k in ARMS}
        order = None
        if seven:
            g = ds.split('_')[0]
            for folder,arms in [('llm',LLM),('controls',EXTRA)]:
                with np.load(root/folder/(ds+'.npz')) as f:
                    np.testing.assert_array_equal(ids,f['ids'])
                    np.testing.assert_array_equal(dates,f['dates'])
                    for arm in arms:
                        if folder=='llm':
                            p[arm] = np.broadcast_to(f[arm],(3,len(ids)))
                        else:
                            p[arm] = f[arm]
                            prob[arm] = f['prob_'+arm]
            t = old[ds]
            np.testing.assert_array_equal(t['ids'],ids)
            np.testing.assert_array_equal(t['dates'],dates)
            p.update(timecap=t['pred']['original'],specialized=t['pred']['protected'])
            prob.update(specialized=t['trace']['main'])
            order = t['order']
        else:
            g = 'ett' if ds.startswith('ETT') else ds
            d = ext.windows(ds)
            for k,a in [('ids',ids),('dates',dates),('clock',clock)]:
                np.testing.assert_array_equal(a,getattr(d,k)[d.test])
        k = prob['unified'].shape[-1]
        for v in p.values():
            assert v.shape==(3,len(ids)) and np.isin(v,np.arange(k)).all()
        for q in prob.values():
            assert q.shape==(3,len(ids),k) and np.isfinite(q).all() and q.min()>=0 and q.max()<=1
            np.testing.assert_allclose(q.sum(-1),1,rtol=0.,atol=1e-6)
        (main if seven else other)[ds] = dict(ids=ids,dates=clock,stamp=dates,group=g,n_classes=k,
                                             pred=p,prob=prob,order=order)
    return main,other,dict(numeric=numeric,llm=llm,truth=snap['targets'],code=gd.sha(__file__),
        block=BLOCKS,sensitivity=LONG,extra_hashes={name:h for name,(_,h) in ext.FILES.items()})


def majority(v,k):
    return np.eye(k)[v].sum(0).argmax(-1)


def contrasts(seven):
    arms = [*ARMS,'argmax','fixed_max']+([*EXTRA,*OLD,*LLM] if seven else [])
    pairs = [('unified',k) for k in arms if k!='unified']+[('argmax','fixed_max')]
    if seven:
        pairs += [('transfer','transfer_flat'),('local','local_flat'),('transfer','local'),
                  ('transfer','timecap'),('assisted','single'),('assisted','timecap'),('assisted','unified')]
    return pairs


def analyse(tasks,pairs,blocks,dest):
    dest.mkdir()
    votes = {ds:{arm:majority(a,t['n_classes']) for arm,a in t['pred'].items()} for ds,t in tasks.items()}
    hard = evaluate(tasks,pairs,blocks,5000,2026,SEEDS,votes)
    _check(hard,tasks,votes,pairs)
    soft = paired(tasks,pairs,blocks)
    assert hard['config']['groups']==soft['config']['groups']
    metadata(dest/'categorical.json',hard)
    metadata(dest/'probability.json',soft)
    eq = hard['config']['aggregate']
    rows,changes = [],[]
    for name,s in hard['scores'].items():
        for k,v in s.items():
            score={**v,**soft['scores'][name].get(k,{})}
            row=dict(ds=name,arm=k)
            for m in (*METRICS,*SOFT):
                row[m]=score.get(m,{}).get('mean')
                row[m+'_sd']=None if k in (*LLM,'fixed','fixed_max') else score.get(m,{}).get('std')
            rows.append(row)
        for a,b in pairs:
            key=a+'-'+b
            v={**hard['pairs'][name][key],**soft['pairs'][name].get(key,{})}
            counts=hard['pairs']['pooled' if name==eq else name][key]['mcnemar']['primary']
            row=dict(ds=name,new=a,reference=b,**counts)
            for m in (*METRICS,*SOFT):
                row[m]=v.get(m,{}).get('mean')
                row[m+'_lo'],row[m+'_hi']=v.get(m,{}).get('ci',[None,None])
            changes.append(row)
        print(dest.name,name,'F1',*(f"{k} {s[k]['f1']['mean']*100:.2f}" for k in
              ('unified','flat','fixed','static',*OLD,*LLM) if k in s),flush=True)
    table(dest/'metrics.csv',rows)
    table(dest/'pairs.csv',changes)
    if blocks==LONG:
        return
    ledger,skills,policy=[],[],[]
    for ds,t in tasks.items():
        y = t['y']
        v = votes[ds]
        for j,uid in enumerate(t['ids']):
            ledger.append(dict(ds=ds,id=uid,date=t['stamp'][j],truth=y[j],**{k:a[j] for k,a in v.items()}))
        for key in ['unified','flat','fixed',*LLM]:
            if key in v:
                skills.append(dict(ds=ds,arm=key,**gd.skill(y,v[key],t['n_classes'],2026,10000)))
        if 'single' in v:
            a,b,c = (v[k] for k in ('single','assisted','unified'))
            policy.append(dict(ds=ds,n=len(y),disagree=int(sum(a!=c)),changed=int(sum(a!=b)),
                               followed=int(sum((a!=c)&(b==c))),rejected=int(sum((a!=c)&(b==a))),
                               corrected=int(sum((a!=y)&(b==y))),hurt=int(sum((a==y)&(b!=y)))))
    table(dest/'ledger.csv',ledger)
    table(dest/'skill.csv',skills)
    if policy:
        table(dest/'language.csv',policy)


def run(root,check_only):
    tick = monotonic()
    main,other,spec=prepare(root)
    spec.update(primary=contrasts(True),extra=contrasts(False))
    if check_only:
        print('no outcomes, aligned',[(ds,len(t['ids'])) for ds,t in {**main,**other}.items()])
        return
    out = root/'evaluation'
    out.mkdir()
    metadata(out/'start.json',spec)
    # Single access to the sealed target vectors after all model choices are frozen.
    with np.load(PRIOR/'truth.npz') as f:
        for ds,t in main.items():
            t['y'] = f['author_'+ds][t.pop('order')]
    for ds,t in other.items():
        d = ext.windows(ds)
        x = d.x[d.test]
        scale = np.maximum(1e-6,np.sqrt(np.square(np.diff(x[:,-17:],axis=1)).mean(1)))
        y = ext.final(ds)
        t['y'] = ((y[:,None]-x[:,[-1]]) > scale[:,None]*np.array([-.5,.5])).sum(1)
    for key,tasks in [('seven',main),('external',other)]:
        pairs = contrasts(key=='seven')
        analyse(tasks,pairs,BLOCKS,out/key)
        analyse(tasks,pairs,LONG,out/(key+'_long'))
    seal(out,'receipt.json',tick)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=OUTPUT)
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    run(args.root,args.check_only)
