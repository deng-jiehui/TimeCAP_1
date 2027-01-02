"""Fix the purchase schedule separately from the ranking inside each date's menu."""
from value_daycontrast import (np,read,publish,digest,sha,Path,SEED,SEEDS,TASKS,CLOSE,TRAIN,BASE,TRIAL,
        DEV,FROZEN,CHANNELS,SEQUENCE,PERMUTE,NUMERIC,IDENTITY,FULL,ANON,arrays,all_,fitted,location,catalog,
        ArgumentParser,monotonic,utc,lru_cache,table,HOME,group,features,prior,write_file,NU)
from value_actionplan import (SELECTION,RAW,EXCLUDE,TRANSFER,PREFER,PREV,MATCH,orders as earlier,ORDER)
import value_daycontrast,value_actionplan

ROOT=HOME/'schedules'
CHECK=ROOT/'profile.json'
LOCK=ROOT/'complete.json'
DECISION='separate'
ANONYMOUS='anonymous'
MEASURE='numbers'
STOCK='mean_by_name'
JOINT='combined'
SHUFFLE='permuted'
NET='decision_loss'
NUMBER_GATE='number_gate'
IDENTITY_GATE='name_gate'
REMOVE='remove_generation'
POOL_NAME='pooled_name'
BUY='always_pay'
STOP='average_only'
FIXED='automatic'
QUESTION='generated'
VARIANTS={DECISION:FULL,ANONYMOUS:ANON,MEASURE:NUMERIC,STOCK:IDENTITY}
COMPACT={JOINT:FULL,'combined_anonymous':ANON,'combined_numbers':NUMERIC,POOL_NAME:IDENTITY}
TIMING={NUMBER_GATE:NUMERIC,IDENTITY_GATE:IDENTITY,'anonymous_gate':ANON}
FORCED=(FIXED,JOINT,MEASURE,STOCK,POOL_NAME,QUESTION,SHUFFLE,ANONYMOUS)
OBSERVE=(*VARIANTS,*COMPACT,SHUFFLE,NET,*TIMING)
METHODS=(*OBSERVE,FIXED,QUESTION,BUY,STOP,REMOVE,*(MATCH+k for k in FORCED))
assert len(METHODS)==len(set(METHODS))


def ratings(r):
    out={}
    def get(k,part,goal='gain'):return r['_'.join((k,part,goal))]
    for name,which in VARIANTS.items():
        out[name]=get(which,'average')+get(which,'within')
    for name,which in COMPACT.items():out[name]=get(which,'all')
    out[SHUFFLE]=get(FULL,'average')+get(FULL,'within',PERMUTE)
    out[NET]=get(FULL,'average','fix')+get(FULL,'within','fix')
    for k,source in TIMING.items():out[k]=get(source,'average')+get(FULL,'within')
    return out


def contrast(target,score,rows):
    t=np.stack([target[g].mean(0)for g in rows])
    q=np.stack([score[g].mean(0)for g in rows])
    different=target-score
    err=np.mean((t-q)**2)
    wh=np.mean([target[g].var(0)for g in rows])
    return dict(mean_loss=float(err),null_mean=float((t*t).mean()),
         rank_loss=float(np.mean([different[g].var(0)for g in rows])),null_rank=float(wh))


def development():
    tic=monotonic()
    spec=dict(version=sha(Path(__file__)),past=sha(location(DEV)),seeds=list(SEEDS),seed=SEED)
    if CHECK.exists():assert read(CHECK)['spec']==spec;return
    z=fitted(DEV);y=arrays('rewards')['y'][z['rows']]
    assert max(z['rows'])<len(catalog(TRAIN))
    entries=[all_()[i]for i in z['rows']]
    groups=group(entries)
    results=[];queries=ratings(z)
    for name,score in queries.items():
        objective=1 if name==NET else 0
        p=np.stack([score[g].max(0)>0. for g in groups])
        u=np.stack([y[g][score[g].argmax(0),np.arange(len(SEEDS))]for g in groups])
        chosen=(p[:,:,None]*u).sum(0).mean(0)
        unlimited=u.sum(0).mean(0)
        value=contrast(y[:,:,objective],score,groups)
        results.append(dict(method=name,n=len(groups),rows=len(entries),**value,
            n_query=float(p.sum(0).mean()),earned=float(chosen[0]),net=float(chosen[1]),
            all_earned=float(unlimited[0]),all_net=float(unlimited[1])))
    publish(CHECK,dict(spec=spec,table=table(CHECK.with_suffix('.csv'),results),
             utc=utc(),seconds=monotonic()-tic))


def choose(ratings_,idx,records):
    seeds=len(SEEDS);slot=np.arange(seeds)
    cols=np.array([r['j']for r in records])
    assert len(set(cols))==len(cols)
    scores={k:v[idx].copy()for k,v in ratings_.items()}
    price=np.array([r['benefit']for r in records])
    base=np.array([r['checked']for r in records])
    active=np.array([r['verified']==r['j']for r in records])
    def tile(x):return np.broadcast_to(x[:,None],(len(x),seeds))
    forced={}
    for k,v in scores.items():
        assert v.shape==(len(idx),seeds)and np.isfinite(v).all()
        forced[k]=v.argmax(0)
    selected=scores[DECISION];go=selected.max(0)>0.
    scores[FIXED]=tile(price)
    forced[FIXED]=np.full(seeds,price.argmax()if price.max()>0 else base.argmax())
    scores[QUESTION]=tile(active.astype(float))
    forced[QUESTION]=np.full(seeds,active.argmax())if active.any()else forced[FIXED]
    q={k:np.where(v.max(0)>0.,cols[forced[k]],-1)for k,v in scores.items()}
    q[BUY]=cols[forced[DECISION]]
    q[STOP]=np.where(selected.mean(0)>0.,q[BUY],-1)
    raw=np.array([r['mode']=='previous_question'for r in records])
    keep=(~raw)
    q[REMOVE]=np.full(seeds,-1)
    if keep.any():
        v=selected[keep]
        q[REMOVE]=np.where(v.max(0)>0.,cols[keep][v.argmax(0)],-1)
    for k in FORCED:q[MATCH+k]=np.where(go,cols[forced[k]],-1)
    assert set(q)==set(METHODS)
    assert (selected[forced[DECISION],slot]==selected.max(0)).all()
    return q


def config():
    return dict(sources=sha(location(FROZEN)),procedure=sha(Path(__file__)),development=sha(CHECK),
       old=sha(ORDER),base=sha(BASE),seeds=list(SEEDS),seed=SEED,arms=list(METHODS),primary=DECISION,
       code=[sha(Path(u.__file__))for u in (value_daycontrast,value_actionplan)])


def run():
    if LOCK.exists():reserved();return
    tic=monotonic();v=fitted(FROZEN);config_=config()
    x=ratings(v);entries=[all_()[i]for i in v['rows']]
    assert entries==catalog(CLOSE)
    idx=group(entries)
    book={};rows=[]
    for t in TASKS:
        z=prior(t,CLOSE);q={k:np.full(z['pred'].shape,-1,int)for k in METHODS}
        for g in idx:
            rec=[entries[j]for j in g];r=rec[0]
            if t!=r['t']:continue
            i=r['i']
            assert r['id']==z['ids'][i]and all(m['through']<r['time']for m in rec)
            outcomes=choose(x,g,rec)
            for k,v in outcomes.items():q[k][:,i]=v
            for j,seed in enumerate(SEEDS):
                rows.append(dict(t=t,id=r['id'],seed=seed,n=len(g),high=float(x[DECISION][g,j].max()),
                    mean=float(x[DECISION][g,j].mean()),**{k:int(v[j])for k,v in outcomes.items()}))
        ref,_=earlier(t)
        for k,v in ((FIXED,TRANSFER),(QUESTION,PREFER)):np.testing.assert_array_equal(q[k],ref[v])
        book[t]=dict(ids=digest(z['ids'].tolist()),prior=digest(z['p'].tolist()),q={k:v.tolist()for k,v in q.items()})
    publish(LOCK,dict(spec=config_,orders=book,table=table(LOCK.with_suffix('.csv'),rows),hash=digest(book),
            utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def reserved():
    u=read(LOCK)
    assert u['spec']==config()and u['hash']==digest(u['orders'])and u['table']==sha(LOCK.with_suffix('.csv'))
    return u['orders']


def orders(t):
    u=reserved()[t];z=prior(t,CLOSE)
    assert u['prior']==digest(z['p'].tolist())and u['ids']==digest(z['ids'].tolist())
    return {k:np.array(v,int)for k,v in u['q'].items()}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(DEV,FROZEN))
    if p.parse_args().stage==DEV:development()
    else:run()
