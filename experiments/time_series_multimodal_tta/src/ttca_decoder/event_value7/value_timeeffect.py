"""Preserve the informative-calendar controls when deciding whether to issue the next set of questions."""
from value_evidencepower import (ROOT as SCREEN,MARK as TESTS,DIM,EARLY,TRAIN,SEED,SEEDS,TASKS,
          SETUP,sha,read,publish,table,np,utc,monotonic,ArgumentParser,Path,Counter,defaultdict,
          lru_cache,informative,sequence,normalize,transfer,batches,report,ENOUGH,save_npz)
from value_titleclock import (ROOT,WHEN,WORDS,AUDIT,note,rows,catalog,volume,PLANNED,receipt)
import value_titleclock,value_evidencepower

CONTROL=ROOT/'check.json'
COUNT='volume'
STALE='previous'
CHECK=(*AUDIT,COUNT,STALE)


def by_source(kinds,pointer,ix):
    daily=[]
    for i in ix:
        d=defaultdict(list)
        for j in range(pointer[i],pointer[i+1]):
            if kinds[j]!=PLANNED:d[kinds[j]].append(j)
        daily.append({k:np.asarray(v,int)for k,v in d.items()})
    return daily


def materials(t,s,ix):
    d=volume(t,s);keys=rows(t,s)
    labels_=[r['kind']for r in catalog(s)['tasks'][t]['rows']]
    assert len(labels_)==len(d['owner'])
    return by_source(labels_,d['first'],ix),keys


def collect(t,pre,late):
    a,x=materials(t,EARLY,pre);b,u=materials(t,TRAIN,late)
    m=len(a)+len(b)
    for source in sorted(set().union(*(z.keys()for z in a))):
        if sum(source in r for r in a)<ENOUGH:continue
        v={k:np.full((m,DIM if k!=COUNT else 1),np.nan)for k in CHECK}
        previous=None
        for i,r in enumerate(a+b):
            if source not in r:continue
            features=x if i<len(a)else u
            z=r[source]
            for k in AUDIT:v[k][i]=normalize(features[k][z].mean(0))
            v[COUNT][i,0]=np.log1p(len(z))
            if previous is not None:v[STALE][i]=previous
            previous=v[WORDS][i].copy()
        yield source,v


def run_one(t):
    z,pre,late,ids,p,y,ends=sequence(t)
    stats=[];moves=[];seen=[]
    for name,variants in collect(t,pre,late):
        for tag,x in variants.items():
            ok=np.isfinite(x).any(1)
            if tag==STALE and ok[:len(pre)].sum()<ENOUGH:continue
            m=dict(group='publication',source=name,feature=name,column=-1,view=tag,title=name)
            step=np.concatenate([transfer(p,y,x,h,i,False)for h,i in batches(z,pre,late,ends)])
            stats.extend(report(t,z,pre,late,y,m,ok,step))
            moves.append(step);seen.append(ok[len(pre):])
    return stats,dict(step=np.array(moves),seen=np.array(seen),ix=z['ix'][late])


def config():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),screen=sha(TESTS),setup=sha(SETUP),
           modules=[sha(Path(m.__file__))for m in (value_titleclock,value_evidencepower)],
           contrast=list(CHECK),archive=[sha(receipt(s))for s in (EARLY,TRAIN)],
           embeddings=[sha(note(s))for s in (EARLY,TRAIN)])


def run():
    tic=monotonic();cfg=config()
    if CONTROL.exists():assert read(CONTROL)['spec']==cfg;return
    result=[];checks={}
    for t in TASKS:
        if t not in informative():continue
        ref=ROOT/(t+'.json');f=ref.with_suffix('.npz')
        if not ref.exists():
            scores,d=run_one(t)
            if f.exists():
                with np.load(f,allow_pickle=False)as old:
                    for k,v in d.items():np.testing.assert_array_equal(old[k],v)
            else:save_npz(f,**d)
            publish(ref,dict(spec=cfg,rows=scores,file=sha(f)))
        old=read(ref);assert old['spec']==cfg and old['file']==sha(f)
        checks[t]=sha(ref);result+=old['rows']
        print(utc(),t,len(old['rows'])//3,round(monotonic()-tic,2),flush=True)
    publish(CONTROL,dict(spec=cfg,files=checks,summary=table(CONTROL.with_suffix('.csv'),result),
                     utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':ArgumentParser().parse_args();run()
