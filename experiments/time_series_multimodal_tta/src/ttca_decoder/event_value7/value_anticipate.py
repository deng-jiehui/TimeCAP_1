"""Price an evidence claim separately from issuer selection. Immutable arrays of one-receipt interventions."""
from value_precursor import (ROOT,OUT,MARK,SEED,SEEDS,Path,TASKS,SPEC,SCHEMAS,GUIDANCE,WEATHER,PUBLIC,QUOTE,
       utc,read,sha,digest,publish,table,Counter,np,ArgumentParser,lru_cache,monotonic,defaultdict,
       reports,data,SETUP,STYLE,questions,labels,records,clean,w,request,write,REVISION,verify,
       matches,answers,resolve,WRITTEN,LINKED,cfg2,query,closing,sqlite3,DB,Vectors,signature,title,pieces)
from value_assimilate import (state,history,controls,limit,normal,previous,training,posterior)
from value_skills import slope,adjust,logits,stats,brier,vote
from value_prospect import moved,summary
from value_channels import report
from value_data import save_npz
from value_rehearse import current
from value_index import queries
from hashlib import sha256
import value_precursor,value_askwhen,value_channels,value_assimilate,value_skills,warnings

PHASES=('from_now','nominal')
FACTORS=('windows','reported','simple')
TRANSFER=('surprise','conditional','pooled')
EXTRA=('literal','supplement')
STAGES=('fit','cal','review')
MIN=24
RIDGE=8.
EPS=1.e-9
FOLDER=ROOT/'evidence'


def measurements(j,r,source):
    x=r['x']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        if source=='reported':
            return np.column_stack(list(report(j[0],x).values()))
        if source=='simple':
            return np.column_stack([np.nanmean(a,1)for a in x.values()])
        if source=='windows':
            return np.column_stack([np.nanmean(a[:,sel],1)for a in x.values()
                        for sub,sel in pieces(a.shape[1]).items() if sub!='all'])
        raise KeyError(source)


def center(x,c,a,mask):
    # Predict the reading from the common state only. Each column ignores its own missing entries.
    n=len(c)
    basis=np.concatenate([c,a])
    intercept=np.diag([0.]+[1.]*(basis.shape[1]-1))
    fitted=np.zeros_like(x)
    for i,v in enumerate(x.T):
        ok=mask[:n,i]
        if not ok.any():continue
        obs=c[ok]
        beta=np.linalg.solve(obs.T@obs+intercept,obs.T@v[:n][ok])
        fitted[:,i]=basis@beta
    return np.where(mask,(x-fitted).clip(-3.,3.),0.)


def estimate(h,z,X):
    ix=h['ix'];u=z['ix'];n=len(ix);p=h['p'];k=p.shape[-1]
    assert X.ndim==2 and len(ix)==len(h['y']) and max(h['end'])<min(z['times'])
    empty=np.zeros((len(TRANSFER),len(u),k))
    raw=X[ix]
    active=np.isfinite(raw).sum(0)>=MIN
    if not active.any()or len(np.unique(h['y']))<k:
        return empty,np.zeros(len(u),bool)
    q,mask=normal(raw[:,active],X[u][:,active])
    live=mask[n:].any(1)
    if not mask[:n].any():return empty,live
    r=center(q,h['context'],controls(z),mask)
    delta=[]
    def fit(a):
        rows=mask[:n].any(1)
        scale=np.sqrt(np.mean(np.sum(a[:n][rows]**2,axis=-1)))
        if scale<EPS:return np.zeros_like(empty[0])
        b=slope(a[:n][rows]/scale,h['y'][rows],p[rows],np.ones(rows.sum()),RIDGE)
        return a[n:]@b/scale
    local=fit(r);plain=fit(q)
    pooled=(local+plain)*.5
    for effect in (local,plain,pooled):
        delta.append(np.where(live[:,None],adjust(effect),0.))
    return np.stack(delta),live


def expressions(t,j):
    for focus,variants in matches()[t].items():
        for mode,d in variants.items():
            if d['index']==j:
                yield focus,mode,answers()[t][focus][mode]


def planned(t,j,phase):
    key=labels(t)[j]
    d=reports(t,phase)[key]
    if phase=='nominal' and d is reports(t,PHASES[0])[key]:return
    for mode in FACTORS:yield [j,phase,mode],measurements(key,d,mode)
    master=measurements(key,d,'windows')
    for focus,style,program in expressions(t,j):
        info,x=resolve(d,program)
        if x is None:continue
        yield [j,phase,'literal',focus,style],x[:,None]
        yield [j,phase,'supplement',focus,style],np.column_stack([master,x])


def signature_of(X,h,z):
    key=sha256()
    for ix in (h['ix'],z['ix']):
        values=np.ascontiguousarray(X[ix])
        key.update(str(values.shape).encode())
        key.update(values.tobytes())
    return key.hexdigest()


def compute(t,s):
    h,z=history(t,s)
    plan={};store={};effects=[];ready=[];receipts=[];display=[]
    for j,key in enumerate(labels(t)):
        for phase in PHASES:
            r=reports(t,phase)[key];ix=z['ix']
            ok=r['time'][ix]>0
            assert np.all(r['time'][ix][ok]<z['times'][ok])
            for choice,X in planned(t,j,phase):
                alias=signature_of(X,h,z)
                if alias not in store:
                    change,active=estimate(h,z,X)
                    assert not active[~ok].any()
                    store[alias]=len(effects);effects.append(change);ready.append(active)
                idx=store[alias]
                plan[digest(choice)]=idx
                display.append(dict(key=choice,action=idx,summary=alias))
            receipts.append(ok)
    obs=np.stack(receipts).reshape(len(labels(t)),len(PHASES),-1)
    info=dict(n=len(h['ix']),until=int(max(h['end'])),start=int(min(z['times'])),
               ids=digest(h['ids'].tolist()),options=plan,terms=display)
    arrays=dict(ids=z['ids'],ix=z['ix'],effects=np.stack(effects),ready=np.stack(ready),
          observed=obs,labels=np.array(labels(t)))
    return info,arrays


def marker(s):return FOLDER/s/'complete.json'


def params(s):
    return dict(program=sha(Path(__file__)),parents=[sha(Path(m.__file__))for m in
        (value_precursor,value_askwhen,value_channels,value_assimilate,value_skills)],docket=cfg2(),
          responses=sha(WRITTEN),stage=s,seeds=list(SEEDS),seed=SEED,
          modes=list(TRANSFER),factors=list(FACTORS),regularization=RIDGE,minimum=MIN)


def build(s):
    start=monotonic()
    mark=marker(s);cfg=params(s)
    if mark.exists():
        for t in TASKS:context(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        f=mark.parent/(t+'.npz')
        path=f.with_suffix('.json')
        if path.exists():
            d=read(path)
            assert d['cfg']==cfg and d['file']==sha(f)
        else:
            tick=monotonic();info,arrays=compute(t,s)
            if f.exists():
                with np.load(f,allow_pickle=False)as old:
                    for k,a in arrays.items():np.testing.assert_array_equal(a,old[k])
            else:save_npz(f,**arrays)
            publish(path,dict(cfg=cfg,file=sha(f),detail=info,seconds=monotonic()-tick,utc=utc()))
        files[t]=sha(path)
        print(utc(),s,t,len(read(path)['detail']['options']),round(monotonic()-start,2))
    publish(mark,dict(cfg=cfg,files=files,utc=utc(),seconds=monotonic()-start))


@lru_cache(21)
def context(t,s):
    p=marker(s)
    rec=read(p);file=p.parent/(t+'.json')
    q=read(file)
    assert rec['cfg']==params(s)==q['cfg'] and rec['files'][t]==sha(file)
    assert sha(file.with_suffix('.npz'))==q['file']
    z=state(t,s)
    with np.load(file.with_suffix('.npz'),allow_pickle=False)as raw:bank=dict(raw)
    for k in ('ids','ix'):np.testing.assert_array_equal(z[k],bank[k])
    assert q['detail']['until']<min(z['times'])
    bank['options']=q['detail']['options']
    np.testing.assert_array_equal(labels(t),bank['labels'])
    return z,bank


def lookup(bank,j,phase,name,reader='surprise'):
    k=[int(j),phase,*name]
    if phase=='nominal' and digest(k)not in bank['options']:k[1]=PHASES[0]
    i=bank['options'].get(digest(k),-1)
    if i<0:
        return np.zeros_like(bank['effects'][0,0]),np.zeros_like(bank['ready'][0])
    return bank['effects'][i,TRANSFER.index(reader)],bank['ready'][i]


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=STAGES)
    for s in p.parse_args().stages:build(s)
