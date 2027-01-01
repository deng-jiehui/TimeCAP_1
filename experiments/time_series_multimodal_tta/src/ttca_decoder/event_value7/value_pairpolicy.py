"""Estimate purchase and retention from disjoint periods of paired, settled observations."""
from value_pairupdate import (SEED,SEEDS,TASKS,SPEC,np,sha,Path,read,publish,digest,ArgumentParser,table,
    utc,monotonic,lru_cache,Counter,defaultdict,save_npz,EARLY,TRAIN,CLOSE,PHASES,FITSTAGES,informative,
    state,clean,DAY,query,signature,normalize,indices,ENOUGH,MAXIMUM,TOL,EPSILON,REGULARIZATION,UNIT,
    PENALTY,PRIOR,PRIMARY,CLOUD,ROUTES,base,metadata,HOME,NOW,DELAYED,DELAYS,catalog,FRESH,EDIT,UNION,
    CLOCK,STALE,TOGETHER,NARROW,CANDIDATES,READERS,library,stamp,sealed,past,LEARN,examples,READY,IDLE,
    FACT,HIDE,FLIP,PLANS,receipt,context,order,query_results,effect,cutoff,directions,mechanical,total,
    specification,AUTO,ASK,DENSE,NEWEST,CONDITIONAL,POOL,pricing,correct,multiplier,passage,score,
    projection,coefficient,value,moved,UPDATED,BLIND,REVERSE,REVISIONS,CUE,FINAL,SECOND,PARENT,PANEL,
    memory,plan,lexicon)
from value_linecredit import bids,LEARN as PURCHASE,FIX,possible
from value_trials import strict,absent
from value_panel import posterior
import value_pairupdate,value_pairindex,value_linecredit,value_purchases,value_presspolicy

MODEL=LEARN/'trained'
CONFIG=MODEL/'complete.json'
LANGUAGE=PANEL+(PARENT,)
ATLAS=LANGUAGE+tuple(k+CUE for k in LANGUAGE)
MAIN=UPDATED+CUE
# Only real first proposals, measured survivors and true mutations may enter the policy.
HYPOTHESES=(FACT,FACT+CUE,PARENT,PARENT+CUE,UPDATED,MAIN)
FAMILIES=AUTO+ATLAS+(POOL,)
CHECKS=(FRESH,STALE,CLOCK)
APPLIED=('brier','net','active','seen','index')


def answer(t,b,g,vec):
    ids=mechanical(b,vec)
    for k in ATLAS:
        q=plan()[t][g][k]
        if q['status']==READY:ids[k]=query_results(b,q,lexicon())
    ids[POOL]=np.where(b['count']>0,b['ptr'][:-1],-1)
    for v in ids.values():np.testing.assert_array_equal(v>=0,b['count']>0)
    return ids


def calculate(t):
    fence,paid,eligible=cutoff(t)
    a=context(t,EARLY);b=context(t,TRAIN)
    ix=b['ix'];z=b['z']
    assert max(a['d']['ends'])<min(b['d']['clocks'])and max(z['end'][ix[paid]])<fence
    assert min(z['times'][ix[eligible]])>=fence
    assert max(z['end'][ix])<min(base(t,CLOSE,PRIOR)['times'])
    groups=[];report=[];ledger=[];vectors=[]
    scales={k:pricing(a,b,k,ix[paid])for k in (*CANDIDATES,CLOCK,STALE)}
    for g,r in examples()[t].items():
        section=len(groups);v=r['view'];j=r['category']
        assert memory()[t][g]['until']==fence
        vec=directions(a,v,j,b,paid);alpha=scales[v];vectors.append(vec)
        groups.append(dict(group=g,view=v,category=j,scale=alpha,check={k:scales[k]for k in CHECKS}))
        chosen=answer(t,b,g,vec);ref=chosen[ASK]
        for arm,idx in chosen.items():
            outcome=effect(b,v,idx,alpha,pool=arm==POOL)
            record=total(outcome,eligible)
            shifted=int((idx[eligible]!=ref[eligible]).sum())if arm!=POOL else None
            report.append(dict(task=t,key=g,arm=arm,section=section,view=v,category=j,swaps=shifted,
                     lower=alpha[0],raise_=alpha[1],**record))
            ledger.append({k:outcome[k][eligible]for k in APPLIED})
    assert ledger and groups
    x={k:np.stack([d[k]for d in ledger],axis=1)for k in APPLIED}
    return report,groups,dict(ix=ix[eligible],p=z['p'][:,ix[eligible]].mean(0),vec=np.stack(vectors),**x)


def spec():
    return dict(seed=SEED,seeds=list(SEEDS),algorithm=sha(Path(__file__)),primary=MAIN,
        proposals=sha(FINAL),vectors=sha(receipt(SECOND)),record=[specification(s)for s in FITSTAGES],
        sample=ENOUGH,limit=MAXIMUM,auto=list(AUTO),topics=list(HYPOTHESES),
        code=[sha(Path(m.__file__))for m in (value_pairupdate,value_pairindex,value_purchases,
                                             value_linecredit,value_presspolicy)])


@lru_cache(7)
def prior(t):
    f=MODEL/(t+'.json');dest=f.with_suffix('.npz')
    cfg=read(CONFIG);assert cfg['spec']==spec()
    if t not in informative()or not examples()[t]:return [],[],{}
    assert cfg['files'][t]==sha(f)
    d=read(f);assert d['spec']==cfg['spec']and d['file']==sha(dest)
    with np.load(dest,allow_pickle=False)as a:return d['rows'],d['sources'],dict(a)


def run():
    tic=monotonic();h=spec()
    if CONFIG.exists():
        for t in TASKS:prior(t)
        return
    data=[];files={}
    for t in TASKS:
        if not examples()[t]:continue
        r=MODEL/(t+'.json');dest=r.with_suffix('.npz')
        if not r.exists():
            report,groups,book=calculate(t)
            if dest.exists():
                with np.load(dest,allow_pickle=False)as old:
                    for k,v in book.items():np.testing.assert_array_equal(old[k],v)
            else:save_npz(dest,**book)
            publish(r,dict(spec=h,file=sha(dest),sources=groups,rows=report))
        d=read(r)
        assert d['spec']==h and d['file']==sha(dest)
        data.extend(d['rows']);files[t]=sha(r)
        print(utc(),t,len(d['rows']),sum(q['price']>0 for q in d['rows']),round(monotonic()-tic,1),flush=True)
    publish(CONFIG,dict(spec=h,files=files,score=table(CONFIG.with_suffix('.csv'),data),seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.parse_args();run()
