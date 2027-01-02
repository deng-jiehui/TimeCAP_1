"""Search public updates. Only newly published, changed quantities qualify, one fact per request."""
from value_daytrade import (np,SEED,SEEDS,sha,digest,read,publish,table,monotonic,utc,lru_cache,
      Path,ArgumentParser,TASKS,SEAL,eligible,bank,rows,TRAIN,CLOSE,FINAL,vectors,
      prior,dates,VALID,CHECK,TURN,WARMUP,SPLITS,LATER,PRESET,FOUNDATION,
      OPTIONS,form,drafts,PILOT,options,lookup,programs,schema,signature_,arrange,
      vi,META,BASE,DEPOT,storage,fetch,locations,portion,offset,write_file,info,forecast_panel,
      select,learned,SETUP,MEAN,pay,TOP,record)
from value_signalbook import FINISH,REPORT
import value_signalbook,value_daytrade,value_index

ROOT=BASE/'updates'
STORE=DEPOT/'updates'
LABEL='as_reported_differences'
READY=META/(LABEL+'.json')
RULE='New issue versus the most recent strictly earlier retained clock, if unique. Same source, object, quantity and aggregation.'
REQUEST='Top cosine among actual changes in one record. No outcome or parameter of the reader enters this search.'
CASES=(LATER,CLOSE,FINAL)


def describe(field):
    # Field names are the publisher adapter's original metadata. Never name target labels or append annotations.
    assert field['stat']==REPORT
    return (field['service']+' / '+field['subject']+' / '+field['quantity']).strip()


@lru_cache(7)
def scope(t):
    md,_=bank(t)
    ids=[j for j,x in enumerate(md)if x['stat']==REPORT]
    names=[describe(md[j])for j in ids]
    assert names or t not in eligible()
    assert len(set(names))==len(names)
    return names,np.array(ids,int)


def vocabulary():
    return sorted({k for t in TASKS for k in scope(t)[0]})


def config():
    return dict(source=sha(FINISH),seed=SEED,seeds=list(SEEDS),encoder=vi.EMB.name,
       field=REPORT,rule=RULE,request=REQUEST,codes=[sha(Path(v.__file__))for v in
           (value_signalbook,value_index)],script=sha(Path(__file__)))


def encode(g):
    assert g in (0,1)
    # Physical RTX 3090 0/1 only. Common launcher and encoder verify CUDA logical 2/3 before loading.
    with storage():vi.ingest(LABEL,vocabulary(),g,config())


@lru_cache(1)
def labels():return fetch(LABEL,vocabulary(),config())


def predecessor(clock):
    # Equal-time targets do not reveal a new publication to one another.
    assert np.all(np.diff(clock)>=0)
    j=np.searchsorted(clock,clock,side='left')-1
    many=(j>0)&(clock[j.clip(min=0)]==clock[(j-1).clip(min=0)])
    return np.where(many,-1,j)


def paired(now,at,clock):
    assert np.all((at==0)==(~np.isfinite(now)))and np.all(at<clock[:,None])
    prev=predecessor(clock);j=prev.clip(min=0)
    code=(prev[:,None]>=0)&(at>at[j])&(at[j]>0)&(now!=now[j])
    x=np.where(code,now-now[j],np.nan)
    assert np.array_equal(code,np.isfinite(x))
    return x


@lru_cache(7)
def raw(t):
    names,j=scope(t)
    _,r=bank(t)
    x=r['x'][:,j];at=r['stamp'][:,j]
    assert np.array_equal(r['cost'][:,j],np.isfinite(x).astype(int))
    dx=paired(x,at,r['times'])
    j0=predecessor(r['times'])
    prev=np.where(j0[:,None]>=0,at[j0.clip(min=0)],0)
    return dict(dx=dx,x=x,at=at,prev=prev,ids=r['ids'],times=r['times'],split=r['tags'])


def updates(t,s):
    all_=raw(t);z=rows(t,s);ix=np.flatnonzero(all_['split']==s)
    for k in ('ids','times'):np.testing.assert_equal(all_[k][ix],z[k])
    return {k:v[ix]for k,v in all_.items()if k!='split'}


@lru_cache(3)
def service(s):
    assert s in CASES
    if s==LATER:
        links=lookup(PRESET,s,schema,programs)[1]
        extra=lookup(PILOT,s,signature_,arrange)[1]
        return links|extra
    return lookup(value_daytrade.LOCKED,s,value_daytrade.request_spec,value_daytrade.acquire)[1]


def addresses(t,s):
    if s==LATER:return drafts(s)[t]
    assert s in (CLOSE,FINAL)
    return value_daytrade.acquire(value_daytrade.LOCKED,t,s)


def find(vectors_,phrases_,m,k,fresh):
    n=len(fresh)
    out=np.full((n,len(k)),-1,int);best=np.zeros_like(out,float);words=np.zeros_like(out,int)
    seen=np.zeros_like(out,bool);cache={}
    for i,row in enumerate(phrases_):
        have=np.flatnonzero(fresh[i])
        for j,name in enumerate(k):
            line=row[name]
            if not line:continue
            seen[i,j]=True;words[i,j]=len(line.split())
            code=vi.signature(line)
            if not len(have):continue
            if code not in cache:cache[code]=m@vectors_[code]
            scores=cache[code][have]
            ix=scores.argmax()
            out[i,j]=have[ix];best[i,j]=scores[ix]
    assert np.array_equal(out>=0,seen&fresh.any(1,keepdims=True))
    return dict(position=out,similarity=best,words=words,asked=seen,counts=fresh.sum(1))


def locate(t,s):
    if s!=LATER:assert s in (CLOSE,FINAL)
    z=info(t,s);r=updates(t,portion(s));idx=locations(t,s)
    seq=addresses(t,s)
    np.testing.assert_equal(z['ids'],r['ids'][idx])
    terms=scope(t)[0]
    matrix=np.stack([labels()[vi.signature(a)]for a in terms])if terms else np.empty((0,0))
    found=find(service(s),seq,matrix,OPTIONS,np.isfinite(r['dx'][idx]))
    selected=found['position'];i,j=np.nonzero(selected>=0)
    field=selected[i,j];now=r['at'][idx[i],field];then=r['prev'][idx[i],field]
    assert np.all((0<then)&(then<now)&(now<z['times'][i]))
    assert np.all(np.isfinite(r['dx'][idx[i],field]))
    out=dict(ids=z['ids'],times=z['times'],**found)
    for k in ('at','prev','dx'):
        a=np.zeros_like(selected,dtype=r[k].dtype)
        a[i,j]=r[k][idx[i],field]
        out[k]=a
    return out


def sources(s):
    p=sha(form(s))
    if s==LATER:
        return [p,sha(value_daytrade.checkpoint(PRESET,s)),sha(value_daytrade.checkpoint(PILOT,s))]
    return [p,sha(value_daytrade.mark_(s)),sha(value_daytrade.checkpoint(value_daytrade.LOCKED,s))]


def proof(s):return ROOT/s/'updates.json'


def paths(t,s):return ROOT/s/(t+'.json'),STORE/s/(t+'.npz')


def conditions(s):
    return config()|dict(stage=s,prior=sha(SEAL),offer=sources(s),terms=sha(READY),
         options=list(OPTIONS),authority=sha(Path(value_daytrade.__file__)))


def search(s):
    start=monotonic();cfg=conditions(s);done=proof(s)
    if not done.exists():
        files={};summary=[]
        for t in TASKS:
            f,p=paths(t,s)
            if not f.exists():
                x=locate(t,s);write_file(p,x)
                records=[]
                for j,k in enumerate(OPTIONS):
                    asked=x['asked'][:,j];ix=x['position'][:,j];hits=ix>=0
                    records.append(dict(task=t,action=k,n=len(ix),asked=int(asked.sum()),returned=int(hits.sum()),
                         candidates=int(x['counts'][asked].sum()),fields=len(set(ix[hits]))))
                publish(f,dict(cfg=cfg,rows=records,file=sha(p)))
            d=read(f)
            assert d['cfg']==cfg and d['file']==sha(p)
            summary+=d['rows'];files[t]=sha(f)
            print(utc(),s,t,round(monotonic()-start,2),flush=True)
        publish(done,dict(cfg=cfg,files=files,table=table(done.with_suffix('.csv'),summary),
                utc=utc(),seconds=monotonic()-start))
    a=read(done)
    assert a['cfg']==cfg and a['table']==sha(done.with_suffix('.csv'))


@lru_cache(7)
def receipt(t,s):
    d=read(proof(s));f,p=paths(t,s)
    assert d['cfg']==conditions(s)and d['files'][t]==sha(f)and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as a:return dict(a)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('audit','encode',*CASES))
    cli.add_argument('--physical',type=int,choices=(0,1))
    a=cli.parse_args()
    if a.stage=='audit':
        print(len(vocabulary()),[(t,len(scope(t)[1]),np.isfinite(raw(t)['dx']).any(1).sum())for t in TASKS])
    elif a.stage=='encode':encode(a.physical)
    else:search(a.stage)
