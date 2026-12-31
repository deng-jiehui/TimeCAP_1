"""Fit two distinct action values, one before a request, the other after receipt of just one article."""
from value_opening import (OUT,SEED,SEEDS,TASKS,Path,np,read,sha,digest,publish,table,utc,action,
                 source_free,BASE,SCALE,posterior,ledger,views,monotonic,strict,absent,ArgumentParser,
                 lru_cache,condition,revision,flag,manifest,defaultdict)
from value_incremental import limit,MIN,training,phases,SETUP,SPEC
from value_dispatch import library
from value_literal import require
from value_check import brier
from value_data import save_npz,Counter
import value_opening
import value_incremental

HOME=OUT/'catalogue/consequence'
EPS=1.e-10
WEIGHT=.5
KERNEL=8.
RESERVE=16.
ACTIONS=('innovation','overlap','direction')
CONTROLS=('no_change','expected','previous')
MODES=('events','identity','permutation')
SIZES=(.0,.25,.5,1.)


def contract(stage):
    return dict(input=[sha(flag(s))for s in phases(stage)],baseline=sha(SETUP),literal=require(),
            estimator=sha(Path(value_incremental.__file__)),reader=sha(Path(value_opening.__file__)),
            kernel=KERNEL,reserve=RESERVE,actions=list(ACTIONS),controls=list(CONTROLS),
            cost=0.,policy=sha(Path(__file__)),limits=list(SIZES),seed=SEED,seeds=list(SEEDS))


def features(z):
    """Forecast-only state. No target observation, published value, query result or publication indicator."""
    p=z['p'].mean(0)
    score=(z['off']+z['slope']*z['p']).mean(0)
    scale=z['slope'].mean((0,2))
    d=score-score.mean(-1,keepdims=True)
    d=d/np.maximum(scale[:,None],EPS)
    return np.column_stack([np.sqrt(p),np.clip(d,-1.,1.)])



def similarity(query,archive,rate=KERNEL):
    v=query@archive.T
    d=np.square(query).sum(1)[:,None]+np.square(archive).sum(1)[None]-2*v
    return np.exp(-rate*d.clip(min=0.))


def history(t,stage,name):
    """One target per decision. Do not reuse duplicates of the same published edition."""
    end=limit(t,stage)
    used=set()
    out=defaultdict(list)
    for part in phases(stage):
        assert part in ('fit','cal')
        z=source_free(t,part,BASE)
        trace=ledger(t,part).get(name)
        if trace is None:continue
        ix=[]
        for i in np.flatnonzero(trace['seen'][:,1]&(z['end']<end)):
            doc=trace['doc'][i]
            if doc in used:continue
            assert doc and trace['times'][i,1]<z['times'][i]<z['end'][i]<end
            used.add(doc)
            ix.append(i)
        if not ix:continue
        idx=np.array(ix)
        y=training(t)[z['ix'][idx]]
        for key in ('p','off','slope','pred'):out[key].append(z[key][:,idx])
        for key in ('ids','times','end'):out[key].append(z[key][idx])
        for key in (*ACTIONS,'expected','reference','forecast','seen','doc'):
            if key=='reference':out[key].append(np.repeat(trace[key][None],len(idx),0))
            else:out[key].append(trace[key][idx])
        out['prior'].append(trace['seen'][idx,0]&(trace['times'][idx,0]<trace['times'][idx,1]))
        out['y'].append(y)
    if not out or len(used)<MIN:return None
    a={k:np.concatenate(v,axis=int(k in ('p','off','slope','pred'))) for k,v in out.items()}
    assert a['end'].max()<end and (np.diff(a['times'])>=0).all()
    assert len(set(a['ids']))==len(a['ids'])==len(set(a['doc']))
    return a


def responses(a,kind):
    current=revision(a['p'],a[kind][:,1],1.)
    earlier=revision(a['p'],a[kind][:,0],1.)
    expected=revision(a['p'],a['expected']if kind=='direction'else np.zeros_like(current),1.)
    return current,earlier,expected


def objective(p,y,d):
    """Separate linear term and quadratic penalty of a proper score improvement."""
    obs=np.eye(p.shape[-1])[y]
    swing=condition(p,d,WEIGHT)-p
    return ((obs-p)*swing).sum(-1).mean(0),.5*(swing*swing).sum(-1).mean(0)


def credits(a,kind='innovation',mode='events'):
    y=a['y']
    if mode=='permutation':
        y=np.random.default_rng(SEED).permutation(y)
    raw=brier(a['reference'],y)-brier(a['forecast'][:,1],y)
    x,u,b=responses(a,kind)
    pos,risk=objective(a['p'],y,x)
    old,oldrisk=objective(a['p'],y,u)
    static,staticrisk=objective(a['p'],y,b)
    gain=pos-risk
    # An uninformative posterior shift must not turn into a valuable acquisition.
    paid=gain-np.maximum(static-staticrisk,0.)
    comparison=gain-np.where(a['prior'],old-oldrisk,0.)
    value=.5*(paid+comparison)
    if mode=='identity':value=gain
    useful=(a['forecast'][:,1]-a['reference'])
    return dict(signal=x,effect=pos,loss=risk,raw=raw,excess=paid,fresh=comparison,
                direct=gain,value=value,contrast=useful)


def confidence(w,x):
    """Weighted history. A zero-valued fictitious observation is not a positive reward."""
    return (w@x)/(RESERVE+w.sum(1))



def label(a):
    d=library()['facts'][str(a['doc'][-1])]
    return ' '.join(d['name'].split())[:145]


def estimate(t,stage,mode):
    z=source_free(t,stage,BASE)
    assert t in read(SETUP)['eligible']
    state=features(z)
    forecasts=[]
    for name in sorted(ledger(t,'fit')):
        a=history(t,stage,name)
        if not a:continue
        w=similarity(state,features(a))
        for k in ACTIONS:
            reward=credits(a,k,mode)
            # Generic relevance check on past publications, shared over tasks.
            # Cutoffs are frozen at the start of the new stage, including for the reverse control.
            quality=float(np.mean(reward['raw']))
            score=confidence(w,reward['value'])
            forecasts.append(dict(name=name,title=label(a),kind=k,n=len(a['ids']),
                quality=quality,pooled=float(reward['value'].mean()),
                gains={key:float(reward[key].mean()) for key in ('direct','excess','fresh')},
                score=score,available=w.sum(1),last=int(a['end'].max()),sample=digest(list(a['ids']))))
    return z,forecasts


def plan(z,ranked):
    n=len(z['ids'])
    plans=[]
    for i in range(n):
        items=sorted((r for r in ranked if r['quality']>0),key=lambda r:-r['score'][i])
        who=items[0]if items else None
        num=0. if who is None else float(who['score'][i])
        allowed=bool(who is not None and num>0.)
        assert all(r['last']<z['times'][i] for r in items)
        plans.append(dict(id=str(z['ids'][i]),when=int(z['times'][i]),request=allowed,
             gain=num,topic=who['title'] if who else '',source=who['name'] if who else '',
             mechanism=who['kind']if who else '',n=who['n']if who else 0))
    return plans


def location(stage):return HOME/stage/'evolution.json'


def create(stage):
    f=location(stage)
    cfg=contract(stage)
    if f.exists():
        assert read(f)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    start=monotonic()
    out={}
    for t in TASKS:
        out[t]={}
        for mode in MODES:
            z,ranks=estimate(t,stage,mode)
            rows=plan(z,ranks)
            stats=[{k:v for k,v in r.items()if k not in ('score','available')}for r in ranks]
            out[t][mode]=dict(samples=rows,stats=stats)
            print(utc(),stage,mode,t,Counter(r['source'] if r['request']else 'stop' for r in rows))
    publish(f,dict(spec=cfg,tasks=out,hash=digest(out),seconds=monotonic()-start,utc=utc()))


@lru_cache(None)
def memory(stage):
    a=read(location(stage))
    assert a['spec']==contract(stage)and a['hash']==digest(a['tasks'])
    return a['tasks']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    create(p.parse_args().stage)
