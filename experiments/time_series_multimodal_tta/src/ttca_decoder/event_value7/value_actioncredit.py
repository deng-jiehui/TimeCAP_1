"""Group simultaneous alternatives under one date weight. Future outcomes never enter a price or update."""
from value_actionencode import (DESK,MARKET,STAGES,SEED,SEEDS,TASKS,sha,Path,read,publish,digest,
        TRAIN,CLOSE,utc,np,ArgumentParser,Counter,monotonic,lru_cache,prior,check,catalog,cases,ANON,
        FULL,MODES,REVISION,SYSTEM,LIMIT,bank,finished,mark,STORE)
from value_actionmarket import table
from value_replyprobe import STAMP,ALIGNED,FIRST_PASS
from collections import defaultdict
import csv,value_actionmarket,value_actionencode

CALENDAR=DESK/'credit'
SPLIT=CALENDAR/'complete.json'
GAIN='loss'
FIX='decisions'
PERMUTE='shuffled'
POLICIES=(GAIN,FIX,PERMUTE)
DIMENSIONS=('net','brier','decision_days','changes','average_flips','checked','benefit','count')
PENALTY=1.
EPS=1.e-10


def observed():
    check()
    h=catalog(TRAIN)
    with (MARKET.parent/'rewards.csv').open()as f:a=list(csv.DictReader(f))
    assert len(h)==len(a)
    out=[]
    for r,k in zip(h,a,strict=True):
        assert k['id']==r['id']and int(k['field'])==r['j']and k['query']==r['request']
        assert r['through']<r['time']<int(k['through'])
        out.append(dict(deadline=int(k['through']),gain=float(k['gain']),net=float(k['delta']),
                  used=bool(float(k['active'])),seen=bool(float(k['seen']))))
    return out


def group(rows):
    by=defaultdict(list)
    for i,r in enumerate(rows):
        key=(r['t'],r['id'])
        by[key].append(i)
    for ids in by.values():
        assert all(int(rows[j]['count'])==len(ids)for j in ids)
        assert len(set(rows[j]['j']for j in ids))==len(ids)
        assert len(set(rows[j]['time']for j in ids))==1
    return list(by.values())


def schedules(fit,cal,outcomes,cutoffs):
    # When two tasks have the same cutoff they share one checkpoint, including its optimizer history.
    plans=defaultdict(list)
    for t in sorted({u['t']for u in cal}):
        through=int(cutoffs[t])
        assert through<=min(u['time']for u in cal if u['t']==t)
        plans[through].append(t)
    keys=group(fit);result=[]
    for stop,tasks in sorted(plans.items()):
        episodes=[u for u in keys if all(outcomes[i]['deadline']<stop for i in u)]
        assert episodes
        episodes=sorted(episodes,key=lambda idx:(fit[idx[0]]['time'],fit[idx[0]]['t'],fit[idx[0]]['id']))
        rows=[i for episode in episodes for i in episode]
        assert max(outcomes[i]['deadline']for i in rows)<stop
        indices=[i for i,r in enumerate(cal)if r['t']in tasks]
        result.append(dict(cut=stop,tasks=tasks,episodes=episodes,actions=rows,forecast=indices,
                 last=max(outcomes[i]['deadline']for i in rows)))
    assert sorted(u for r in result for u in r['forecast'])==list(range(len(cal)))
    return result


def normalized(d,y):
    # An episode with two questions has the same total weight as one with fifty.
    a=np.concatenate(d['episodes'])
    w=np.concatenate([np.full(len(g),1./len(g))for g in d['episodes']])
    assert abs(w.sum()-len(d['episodes']))<1.e-7
    size=float(np.sqrt(np.average(y[a]**2,weights=w)))
    v=np.zeros_like(y)
    if size>EPS:v[a]=y[a]/size
    return v,size


def targets(d,evidence,mode,seed):
    assert seed in SEEDS and mode in POLICIES
    k='net'if mode==FIX else 'gain'
    y=np.zeros(len(evidence),float)
    for i in d['actions']:
        assert evidence[i]['deadline']<d['cut']
        y[i]=evidence[i][k]
    if mode==PERMUTE:
        rng=np.random.default_rng(seed)
        for h in d['episodes']:
            order=rng.permutation(h)
            y[h]=y[order]
    return normalized(d,y)


def features(r):
    u=np.asarray([[v[k]for k in DIMENSIONS]for v in r],float)
    assert np.isfinite(u).all()
    return u


def fit_ridge(plan,y,train,current):
    a=np.array(plan['actions'])
    w=np.concatenate([np.full(len(idx),1./len(idx))for idx in plan['episodes']])
    X=train[a];Y=y[a]
    center=np.average(X,weights=w,axis=0)
    sd=np.sqrt(np.average((X-center)**2,weights=w,axis=0))
    y0=np.average(Y,weights=w)
    def apply(x):return (x-center)/np.where(sd>EPS,sd,1.)
    Z=apply(X)
    beta=np.linalg.solve(Z.T@(w[:,None]*Z)+PENALTY*np.eye(Z.shape[1]),Z.T@(w*(Y-y0)))
    return y0+apply(current[plan['forecast']])@beta


def config():
    return dict(seed=SEED,seeds=list(SEEDS),prior=sha(ALIGNED),screen=sha(FIRST_PASS),data=sha(MARKET),
        calibration_source=sha(Path(__file__)),encoder=sha(Path(value_actionencode.__file__)),
        actions=sha(Path(value_actionmarket.__file__)),penalty=PENALTY,columns=list(DIMENSIONS),
        policies=list(POLICIES),versions=list(MODES),revision=REVISION,limit=LIMIT)


def run():
    if SPLIT.exists():readback();return
    tic=monotonic();cfg=config()
    h=catalog(TRAIN);d=catalog(CLOSE)
    evidence=observed()
    p=schedules(h,d,evidence,{t:int(min(prior(t,CLOSE)['times']))for t in TASKS})
    numeric=np.empty(len(d));stats=[]
    for job in p:
        g=job['actions']
        gain,scale=targets(job,evidence,GAIN,SEEDS[0])
        numeric[job['forecast']]=fit_ridge(job,gain,features(h),features(d))
        u=dict(cut=job['cut'],n=len(job['episodes']),n_actions=len(g),
           positive=sum(evidence[i]['gain']>0. for i in g),zero=sum(evidence[i]['gain']==0. for i in g),
           scale=scale,eligible=len(job['forecast']),last=job['last'])
        stats.append(u)
        print(utc(),u,flush=True)
    assert np.isfinite(numeric).all()
    publish(SPLIT,dict(config=cfg,summary=table(SPLIT.with_suffix('.csv'),stats),
         plans=p,linear=numeric.tolist(),digest=digest([p,numeric.tolist()]),utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def readback():
    r=read(SPLIT)
    assert r['config']==config()and r['summary']==sha(SPLIT.with_suffix('.csv'))
    assert digest([r['plans'],r['linear']])==r['digest']
    return r


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
