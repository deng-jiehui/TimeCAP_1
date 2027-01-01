"""Offline aggregate information probes. No search policy, no best-of-list oracle, no access to review answers."""
from value_exposures import (TASKS,SEED,SEEDS,SPEC,OUT,AREA,np,data,Path,read,sha,MARK,load,normalize,
        utc,monotonic,publish,table,save_npz,digest,ArgumentParser,lru_cache,defaultdict,
        OLD,GUIDANCE,WEATHER,PUBLIC,QUOTE,ALERT,TERM,FIXED_EQUIVALENT)
from value_skills import state,training,posterior,stats,metrics,brier,vote
from value_spine import load as spine,stamp
from value_data import permutation
from hashlib import sha256
from sklearn.ensemble import ExtraTreesClassifier
import sklearn,value_exposures,value_spine

ROOT=AREA/'audit'
MODEL=dict(n_estimators=128,min_samples_leaf=4,max_features='sqrt',n_jobs=1,criterion='entropy')
MIN=24
EPS=1.e-10
PACKS=('regular','extended','issued','short','curves','all','all_issued','forecasts','observed','source_only')
DIAGNOSTIC=('fit','cal')


def choose(typ,g,mode):
    basic=typ==FIXED_EQUIVALENT
    if mode=='regular':return False
    if mode=='extended':return basic
    if mode=='curves':return g in OLD
    if mode=='issued':return not basic and g not in OLD
    if mode=='all_issued':return not basic
    if mode=='short':return g in (GUIDANCE,WEATHER,QUOTE,PUBLIC,TERM,ALERT)
    if mode=='forecasts':return typ=='outlook'
    if mode=='observed':return typ in ('surveillance','quotes','volatility')
    assert mode in ('all','source_only')
    return True


def columns(d,mode):
    group=np.array([choose(a,b,mode)for a,b,u,title in d['records']])
    return group[d['group']]


def pack(x,ix,query):
    # Normalization, selection and equivalence testing are training-only.
    early=x[ix]
    keep=(np.isfinite(early).sum(0)>=MIN)
    a,b=normalize(early[:,keep],x[query][:,keep])
    if a.shape[1]>0:
        _,j=np.unique(a,axis=1,return_index=True)
        a=a[:,np.sort(j)];b=b[:,np.sort(j)]
    return a,b


def predict(x,test,y,k,seed):
    tree=ExtraTreesClassifier(**MODEL,random_state=seed)
    tree.fit(x,y)
    p=np.zeros((len(test),k))
    p[:,tree.classes_]=tree.predict_proba(test)
    return p


def columns_at(t,s):
    z=state(t,s);r=spine(t,s);d=load(t)
    bound=int(r['m'])
    causes=data(t)
    assert causes['end'][bound-1]<min(z['times'])
    assert np.array_equal(z['ids'],d['ids'][z['ix']])
    ix=np.flatnonzero((np.arange(len(d['ids']))<bound)&(causes['source']!='support'))
    assert not set(z['ix'])&set(ix)
    y=training(t)[ix]
    np.testing.assert_array_equal((r['actual'][ix,None]>r['cuts'][ix]).sum(1),y)
    # The fixed representation only uses the target series, its summary and the original regular sources.
    reg=np.column_stack([r['x'].mean(0),r['cuts']])
    a,b=pack(reg,ix,z['ix'])
    return z,d,ix,y,a,b


def compute(t,s):
    z,d,ix,y,base,new=columns_at(t,s)
    k=z['p'].shape[-1]
    scores={};ledger=[];stored={}
    for mode in PACKS:
        pos=columns(d,mode)
        x,u=pack(d['matrix'][:,pos],ix,z['ix'])
        if mode!='source_only':
            x,u=np.column_stack([base,x]),np.column_stack([new,u])
        assert len(y)>0 and x.shape[1]>0
        key=digest([x.shape,sha256(x.tobytes()).hexdigest(),sha256(u.tobytes()).hexdigest()])
        if key not in stored:
            stored[key]=np.stack([predict(x,u,y,k,seed)for seed in SEEDS])
        scores[mode]=stored[key]
        ledger.append(dict(mode=mode,n=len(y),features=x.shape[1],signature=key))
    return dict(ids=z['ids'],ix=z['ix'],readers=list(scores),p=np.stack(list(scores.values()))),ledger


def name(s):return ROOT/s/'complete.json'


def settings(s):
    return dict(software=sha(Path(__file__)),inputs=sha(MARK),state=sha(stamp(s)),stage=s,
            library=sklearn.__version__,programs=[sha(Path(m.__file__))for m in (value_exposures,value_spine)],
            model=MODEL,minimum=MIN,seed=SEED,seeds=list(SEEDS),scope='offline diagnostic')


@lru_cache(14)
def forecasts(t,s):
    path=name(s);meta=read(path)
    assert meta['spec']==settings(s)
    flag=path.parent/(t+'.json')
    assert sha(flag)==meta['files'][t]and sha(flag.with_suffix('.npz'))==read(flag)['file']
    with np.load(flag.with_suffix('.npz'),allow_pickle=False)as f:d=dict(f)
    z=state(t,s)
    for k in ('ids','ix'):np.testing.assert_array_equal(z[k],d[k])
    return z,dict(zip(d['readers'],d['p'],strict=True))


def save(s):
    start=monotonic()
    path=name(s);cfg=settings(s)
    if path.exists():
        for t in TASKS:forecasts(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        dest=path.parent/(t+'.json')
        if dest.exists():
            prior=read(dest)
            assert prior['spec']==cfg and prior['file']==sha(dest.with_suffix('.npz'))
        else:
            tick=monotonic()
            rec,history=compute(t,s)
            f=dest.with_suffix('.npz')
            if f.exists():
                with np.load(f,allow_pickle=False)as old:
                    for k,v in rec.items():np.testing.assert_array_equal(old[k],v)
            else:save_npz(f,**rec)
            publish(dest,dict(spec=cfg,file=sha(f),inputs=history,seconds=monotonic()-tick,utc=utc()))
        files[t]=sha(dest)
        print(utc(),s,t,round(monotonic()-start,1))
    publish(path,dict(spec=cfg,files=files,seconds=monotonic()-start,utc=utc()))


def plans(z,p):
    yield 'fixed',z['p']
    for name,q in p.items():
        yield name,q
        yield 'blend_'+name,(q+z['p'])*.5
    for name,q in p.items():
        if name=='regular':continue
        delta=q-p['regular']
        # Differential probe. A matched estimator on the original information absorbs generic recalibration.
        d=delta*.5
        w=(z['p']+d).clip(0.,1.)
        w/=w.sum(2,keepdims=True)
        yield 'delta_'+name,np.where(np.any(d!=0.,axis=2,keepdims=True),w,z['p'])


def assess(s):
    path=name(s);start=monotonic();flag=path.parent/'diagnosis.json'
    if flag.exists():
        assert read(flag)['inputs']==sha(path)
        return
    scores=[];summary=defaultdict(list);screen=[]
    for t in TASKS:
        z,values=forecasts(t,s)
        y=training(t)[z['ix']]
        for mode,q in plans(z,values):
            act=posterior(z,q)
            m=metrics(z,y,act,q)
            if s=='fit' and mode=='regular':
                k=q.shape[-1];dec=vote(act,k)
                res=permutation(y,dec,k) if len(np.unique(y))==k else dict(role='negative',permutations=0,
                                         permutation_p=1.,predicted=np.bincount(dec,minlength=k).tolist())
                screen.append(dict(task=t,kappa=m['kappa'],ba=m['ba'],**res))
            f=stats(y,act,q)[:,0]
            scores.append(dict(task=t,mode=mode,n=len(y),**m,
                   **{str(seed):x for seed,x in zip(SEEDS,f)}))
            summary[mode].append([m[c]for c in ('macro_f1','auroc','brier')])
    for key,x in summary.items():
        print(s,key,*(round(v*100,3) for v in np.mean(x,axis=0)))
    out={'rows':table(path.parent/'diagnosis.csv',scores)}
    if screen:
        out['eligibility']=table(path.parent/'precheck.csv',screen)
        for row in screen:print(row)
    publish(flag,dict(inputs=sha(path),summary=out,utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DIAGNOSTIC,nargs='+')
    for s in p.parse_args().stage:
        save(s)
        assess(s)
