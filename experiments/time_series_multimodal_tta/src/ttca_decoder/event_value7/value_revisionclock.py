"""Describe shift in time-to-target and incremental reading skill using settled training records only."""
from value_pairpulse import (SEED,SEEDS,TASKS,SPEC,np,sha,Path,read,publish,digest,ArgumentParser,table,
    utc,monotonic,lru_cache,Counter,defaultdict,EARLY,TRAIN,CLOSE,FITSTAGES,informative,state,OBSERVED,
    DAY,HOME,TEXT,MEASURE,NOW,CANDIDATES,READERS,library,stamp,sealed,returns,balanced,TOL)
from sklearn.metrics import roc_auc_score
import value_pairpulse,value_releasedpairs

LOCATION=HOME/'horizons'
RAW=('routine','before','after','change')


def lag(z,b):
    lead=z['start'][b['ix']]-b['clocks']
    assert np.all(lead>=0)
    return lead


def leadership(x):
    cases=[]
    for v in sorted(set(x)):
        cases.append((int(v),x==v))
    return cases


def roc(y,v,w):
    assert len(y)==len(v)==len(w)
    if len(np.unique(y))<2:return None
    return float(roc_auc_score(y,v,sample_weight=w))


def diagnose(y,p,raw,category,days):
    assert y.min()>=0 and p.shape[-1]==raw.shape[-1]
    weights,count=balanced(days)
    truth=(y==category).astype(int)
    origin,update=raw[:,:,category].T
    values=(p[:,category],origin,update,update-origin)
    for q,v in zip(RAW,values):
        yield dict(signal=q,category=int(category),n=len(y),days=count,positive=int(truth.sum()),
                  prevalence=float(weights@truth/count),row_auc=roc(truth,v,np.ones(len(y))),
                  day_auc=roc(truth,v,weights),std=float(v.std()))


def subsets(t,s):
    z=state(t,s);d=sealed(t,s);phases=leadership(lag(z,d))
    if t not in informative():
        for v,q in phases:yield dict(task=t,stage=s,delay=v,dates=int(q.sum()),eligible=False),None
        return
    a=library(t,s,NOW)
    for v,q in phases:
        meta=dict(task=t,stage=s,delay=v,dates=int(q.sum()),eligible=True)
        assert np.all(d['history'][q]<d['clocks'][q])
        yield meta,(z,d,a,q)


def profile(t,s):
    meta=[];quality=[];effects=[]
    for fields,item in subsets(t,s):
        meta.append(fields)
        if item is None:continue
        z,d,a,q=item
        byday=d['pos']
        for source in sorted(set(a['group'][q[byday]])):
            same=q[byday]&(d['group']==source)
            assert len(set(a['style'][same]))==1
            n=int(np.sum(same))
            match=fields|dict(source=str(source),hits=len(set(byday[same])),offers=n)
            ok=same&(a['style']==TEXT)&(a['local']>=0)
            pos=byday[ok]
            if len(pos):
                for target,truth in (('local',a['local'][ok]),('whole',a['y'][pos])):
                    for j in range(a['p'].shape[-1]):
                        quality.extend(match|dict(target=target)|r for r in diagnose(truth,a['p'][pos],
                                                       a['obs'][ok],j,pos))
            valid=same&d['served'][byday]
            pos=byday[valid]
            if not len(pos):continue
            w,count=balanced(pos)
            for view in READERS:
                g,f=returns(z,d['ix'][pos],d[view][valid],a['y'][pos])
                effects.append(match|dict(view=view,paid_dates=count,improvement=float(w@g),
                    net=float(w@f),moves=int((abs(d[view][valid]).max(1)>TOL).sum())))
    return meta,quality,effects


def run(s):
    tic=monotonic();f=LOCATION/s/'complete.json'
    cfg=dict(program=sha(Path(__file__)),profile=sha(stamp(s,NOW)),seed=SEED,seeds=list(SEEDS),
             stage=s,sources=[sha(Path(m.__file__))for m in (value_pairpulse,value_releasedpairs)])
    if f.exists():
        x=read(f)
        assert x['spec']==cfg and all(sha(f.parent/k)==v for k,v in x['files'].items())
        return
    totals=[[],[],[]]
    for t in TASKS:
        for full,piece in zip(totals,profile(t,s)):full.extend(piece)
    files={k:table(f.parent/k,v)for k,v in zip(('support.csv','scores.csv','increment.csv'),totals)}
    publish(f,dict(spec=cfg,files=files,seconds=monotonic()-tic,utc=utc()))
    print(utc(),s,len(totals[1]),len(totals[2]))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=FITSTAGES)
    run(p.parse_args().stage)
