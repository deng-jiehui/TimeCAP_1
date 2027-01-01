"""One actual record against historically plausible replacements under a single fixed reader."""
from value_probes import (columns_at,TASKS,SEED,SEEDS,SPEC,OUT,AREA,np,data,Path,read,sha,
      MARK,load,normalize,utc,monotonic,publish,table,save_npz,digest,ArgumentParser,lru_cache,defaultdict,
      OLD,FIXED_EQUIVALENT,ExtraTreesClassifier,sklearn,metrics,posterior,training,permutation,vote,stamp,state,
      MIN,MODEL,pack,name)
from value_data import stats
from value_last import limit
from scipy.spatial.distance import cdist
import value_probes,value_exposures,csv
ROOT=AREA/'donors'
STAGES=('fit','cal','review')


@lru_cache(1)
def reviewed():
    path=name('fit').parent/'diagnosis.json'
    ledger=path.with_name('precheck.csv')
    assert read(path)['summary']['eligibility']==sha(ledger)
    with ledger.open(encoding='utf-8')as f:
        return {row['task']for row in csv.DictReader(f)if row['role']=='informative'}


def donors(old,new,mask):
    # Choose by matching the forecast context. Only settled reports can be donors.
    i=np.flatnonzero(mask)
    size=min(len(i),int(np.ceil(np.sqrt(len(i)))))
    assert size>=1 and old.shape[1]==new.shape[1]
    d=cdist(new,old[i],'sqeuclidean')
    return i[d.argsort(axis=1,kind='stable')[:,:size]]


def reference(base,raw):
    p=raw.mean(0)
    assert np.isfinite(p).all() and len(p)==len(base)
    # Equal weight for the regular context and the original forecast on a normalized scale.
    return np.c_[base/np.sqrt(max(base.shape[1],1)),np.sqrt(p.clip(0.,1.))]


def estimate(a,b,y,x,u,donor,live,k,seed):
    reader=ExtraTreesClassifier(**MODEL,random_state=seed)
    reader.fit(np.c_[a,x],y)
    np.testing.assert_array_equal(reader.classes_,np.arange(k))
    n,m=donor.shape
    factual=reader.predict_proba(np.c_[b,u])
    examples=np.c_[np.repeat(b,m,0),x[donor.ravel()]]
    y0=reader.predict_proba(examples).reshape(n,m,k)
    ordinary=y0.mean(1)
    # Missing is a true identity, including the probability. The availability flag is not a question feature.
    factual[~live]=ordinary[~live]
    return dict(actual=factual,reference=ordinary,sd=y0.std(1),
                exemplar=y0[:,0],range_min=y0.min(1),range_max=y0.max(1))


def settings(s):
    return dict(code=sha(Path(__file__)),shared=[sha(Path(m.__file__))for m in (value_probes,value_exposures)],
            eligible=sorted(reviewed()),prescreen=sha(name('fit').parent/'diagnosis.json'),
            data=sha(MARK),support=sha(stamp(s)),seeds=list(SEEDS),seed=SEED,model=MODEL,
            stage=s,minimum=MIN,version=sklearn.__version__)


def flag(s):return ROOT/s/'complete.json'


def scan(t,s,cfg):
    z,d,ix,y,a,b=columns_at(t,s)
    root=flag(s).parent
    sig=digest(cfg)
    m=len(z['ix']);k=z['p'].shape[-1]
    times=data(t)['end'][ix]
    assert max(times)<min(z['times'])
    p=data(t)['p']
    old=reference(a,p[:,ix]);new=reference(b,p[:,z['ix']])
    jobs={}
    for j,(typ,g,issued,title) in enumerate(d['records']):
        if typ==FIXED_EQUIVALENT or g in OLD:continue
        raw=d['matrix'][:,d['group']==j]
        x,u=pack(raw,ix,z['ix'])
        if not x.shape[1]:continue
        mask=np.isfinite(raw[ix]).any(1)
        if mask.sum()<MIN:continue
        # Training support is defined by columns known on the prefix, never by query returns.
        active=(np.isfinite(raw[ix]).sum(0)>=MIN)
        live=np.isfinite(raw[z['ix']][:,active]).any(1)
        at=d['time'][z['ix'],j]
        assert np.all(at[live]>0) and np.all(at[live]<=z['times'][live])
        index=donors(old,new,mask)
        f=root/t/(str(j)+'.npz')
        record=f.with_suffix('.json')
        config=dict(task=t,experiment=sig,source=j,description=[str(typ),str(g),str(issued),str(title)],
             settled=digest(d['ids'][ix].tolist()),query=digest(z['ids'].tolist()),width=x.shape[1],
             regular=a.shape[1],last=int(max(times)),first=int(min(z['times'])),support=int(mask.sum()),
             count=index.shape[1],exposed=int(live.sum()))
        if record.is_file():
            obj=read(record)
            assert obj['spec']==config and obj['data']==sha(f)
        else:
            tick=monotonic()
            results=[estimate(a,b,y,x,u,index,live,k,seed)for seed in SEEDS]
            outputs={name:np.stack([q[name]for q in results])for name in results[0]}
            fields=dict(ids=z['ids'],ix=z['ix'],time=at,neighbors=ix[index],available=live,**outputs)
            if f.exists():
                with np.load(f,allow_pickle=False)as prior:
                    for key,value in fields.items():np.testing.assert_array_equal(prior[key],value)
            else:save_npz(f,**fields)
            publish(record,dict(spec=config,data=sha(f),seconds=monotonic()-tick,utc=utc()))
        jobs[str(j)]=sha(record)
    return jobs


def run(s):
    tick=monotonic()
    cfg=settings(s);where=flag(s)
    if where.is_file():
        for t in TASKS:openings(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        files[t]=scan(t,s,cfg)if t in reviewed()else {}
        print(utc(),s,t,len(files[t]),round(monotonic()-tick,1))
    publish(where,dict(config=cfg,files=files,seconds=monotonic()-tick,utc=utc()))


@lru_cache(21)
def openings(t,s):
    path=flag(s)
    q=read(path)
    assert q['config']==settings(s)
    z=state(t,s)
    g={}
    for j,h in q['files'][t].items():
        r=path.parent/t/(j+'.json')
        datafile=r.with_suffix('.npz')
        assert h==sha(r) and read(r)['data']==sha(datafile)
        with np.load(datafile,allow_pickle=False)as f:d=dict(f)
        for col in ('ix','ids'):np.testing.assert_array_equal(d[col],z[col])
        np.testing.assert_array_equal(d['actual'][:,~d['available']],d['reference'][:,~d['available']])
        g[int(j)]=d
    return z,g


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stages',nargs='+',choices=STAGES)
    for s in parser.parse_args().stages:run(s)
