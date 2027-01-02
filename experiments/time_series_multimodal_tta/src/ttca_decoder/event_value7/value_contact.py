"""Re-resolve exactly the same open questions against an expanded catalogue. No new questions yet."""
from value_unmet import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,DATA,DEPOT,SEAL,build,archive,Counter,EXT)
import value_unmet as supplements
import value_wirelearn as base
import value_wireask as original

SUPPORT=DEPOT/'measurable.json'
TAG='actual_topics'
NEW=DEPOT/'addresses.json'
PATH=DATA/'profile'
LOW=base.K


def independent(raw,period):
    # Each item can be traced to its own edition. Count issues, not website views.
    r=raw['row'][period]
    return np.array([len(np.unique(col[col>0]))for col in r.T],int)


def profile(t):
    d=archive(t);z=base.combine(t)
    i=base.indices(t,z);early=z['phase']==0
    np.testing.assert_equal(d['time'][i],z['times'])
    original_=base.memory(t)
    np.testing.assert_equal(i[early],original_['idx'])
    v=d['x'][i[early]][:,d['inserted']]
    p=z['p'].mean(0)[early]
    x,ok=base.normal(v,v[:0]);s=base.control(p,p[:0],x,ok)
    def extend(key,new):return np.column_stack([original_[key],new])
    a=original_|dict(x=extend('x',s),ok=extend('ok',ok))
    h,valid,n=base.measure(s,ok,a['segments'],a['labels'])
    a.update(corr=extend('corr',h),counts=extend('counts',n),
             enough=np.r_[a['enough'],valid.all(0)])
    names=list(dict.fromkeys(zip(d['kind'],d['field'])))
    a['group']=np.array([names.index((k,f))for k,f in zip(d['kind'],d['field'])])
    a['editions']=np.stack([independent(d,a['idx'][s])for s in a['segments']])
    a['available']=a['editions'].sum(0)>0
    a['mature']=a['enough']&(a['editions'].min(0)>=LOW)
    assert np.all(~a['mature']|a['available'])and a['corr'].shape[1]==len(d['kind'])
    return a


def spec():
    return dict(code=sha(Path(__file__)),index=sha(SEAL),scope=sha(base.LEDGER),at_least=LOW,
     seed=SEED,seeds=list(SEEDS),parents=[sha(Path(m.__file__))for m in (supplements,base,original)])


def path(t):return PATH/(t+'.npz')


@lru_cache(1)
def learn():
    tic=monotonic();build();cfg=spec()
    if not SUPPORT.exists():
        assert not (OUT/'frozen.json').exists()
        rows=[];files={}
        for t in TASKS:
            if t not in base.eligible():continue
            f=DEPOT/(t+'_maturity.json');p=path(t)
            if not f.exists():
                a=profile(t);d=archive(t)
                r=[]
                for k in sorted(set(d['kind'])):
                    sel=d['kind']==k;ed=a['editions'][:,sel]
                    r.append(dict(task=t,source=k,fields=int(sel.sum()),earlier=int(ed[0].max()),
                          later=int(ed[1].max()),available=int(a['available'][sel].sum()),
                          raw=int(a['enough'][sel].sum()),eligible=int(a['mature'][sel].sum())))
                write_file(p,a)
                publish(f,dict(cfg=cfg,rows=r,task=t,file=sha(p)))
            v=read(f);assert v['cfg']==cfg and v['task']==t and v['file']==sha(p)
            rows+=v['rows'];files[t]=sha(f)
        publish(SUPPORT,dict(cfg=cfg,files=files,table=table(SUPPORT.with_suffix('.csv'),rows),
           seconds=monotonic()-tic,utc=utc()))
    g=read(SUPPORT);assert g['cfg']==cfg and g['table']==sha(SUPPORT.with_suffix('.csv'))
    return g


@lru_cache(6)
def memory(t):
    f=DEPOT/(t+'_maturity.json');p=path(t)
    assert sha(f)==learn()['files'][t]and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as u:return dict(u)


@lru_cache(6)
def text(t):
    a=archive(t)
    return ['Observable condition: '+u+' | '+orig+' | '+name
       for u,orig,name in zip(a['field'],a['origin'],a['name'])]


def texts():
    all_=set()
    for t in base.eligible():
        all_.update(s for s,ok in zip(text(t),memory(t)['available'])if ok)
    for r in original.topics(base.TEXT):
        for k in ('query','topic'):
            if r[k]:all_.add(base.query(r[k],2))
    return sorted(all_)


def config():
    return spec()|dict(training=sha(SUPPORT),parent=sha(original.FOLLOW),
            items=digest(texts()),embedding=base.vi.EMB.name)


def embed(physical):
    assert physical in (0,1)
    # 0/1 map to CUDA_VISIBLE_DEVICES=2/3. The embedding module verifies RTX 3090 before load.
    with base.storage():base.vi.ingest(TAG,texts(),physical,config())


@lru_cache(1)
def vectors():
    f=base.META/(TAG+'.json')
    assert read(f)['spec']['training']==config()
    with base.storage():return base.vi.check_vectors(texts(),f)


@lru_cache(6)
def index(t):
    m=memory(t)
    j=np.flatnonzero(m['available']);v=vectors();labels=text(t)
    x=np.stack([v[base.signature(labels[i])]for i in j]).astype(float)
    return j,x


def match(t,phrase,exclude=-1,valid=None,vector=None):
    # Rank what was observable during the proposal period, regardless of apparent utility.
    # A continuous similarity never establishes that the returned report answers the question.
    if not phrase:return -1
    j,x=index(t);a=archive(t)
    if valid is None:valid=memory(t)['available']
    if exclude>=0:valid=valid&(a['issuer']!=a['issuer'][exclude])
    if not valid[j].any():return -1
    if vector is None:vector=vectors()[base.signature(base.query(phrase,2))]
    s=x@vector.astype(float)
    return int(j[np.argmax(np.where(valid[j],s,-np.inf))])


def proposals():
    for r in original.topics(base.TEXT):
        t=r['t'];v=archive(t);a=memory(t)
        j=match(t,r['topic'])if r['arm']!=base.EXTRA else r['first']
        k=match(t,r['query'],j)if j>=0 else -1
        def stream(x):return str(v['kind'][x])if x>=0 else ''
        yield r|dict(proposed=j,proposed_next=k,kind=stream(j),kind_next=stream(k),
               supports_first=j>=0 and bool(a['mature'][j]),
               supports_next=k>=0 and bool(a['mature'][k]))


@lru_cache(1)
def resolved():
    c=config()|dict(embedding_release=sha(base.META/(TAG+'.json')))
    if not NEW.exists():
        assert not (OUT/'frozen.json').exists()
        tic=monotonic();rows=list(proposals())
        publish(NEW,dict(config=c,rows=rows,table=table(NEW.with_suffix('.csv'),rows),
            digest=digest(rows),seconds=monotonic()-tic,utc=utc()))
    v=read(NEW)
    assert v['config']==c and v['table']==sha(NEW.with_suffix('.csv'))and v['digest']==digest(v['rows'])
    return v['rows']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('prepare','embed','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.mode=='prepare':
        print(utc(),learn()['seconds'])
        print(SUPPORT.with_suffix('.csv').read_text())
    elif a.mode=='embed':embed(a.physical)
    else:print(utc(),Counter((r['kind'],r['kind_next'])for r in resolved()if r['arm']==base.BOTH))
