"""Use the same historical source contract with exact addresses, conventional search, or free queries."""
from value_relay import (SEED,SEEDS,TASKS,ROOT,OUT,Path,sha,read,publish,table,digest,Counter,np,
      monotonic,utc,lru_cache,ArgumentParser,topics,description,decoded,written,BROAD,WRITES,DEPLOY,
      effects,stamp,archive)
from value_seekindex import (META,storage,vi,query,Retriever,DB,Vectors,expanded,
        sqlite3,closing,initial,lifetime,patch,check,validate,store,historical,offers_new,signature,section)
from value_predicates import latest
from value_response import compact
from value_journal import leaders
from value_transfer import VERSION
from value_revision import changed,task,lookup as prior
import value_relay,value_transfer,value_revision,value_predicates

BASE=ROOT/'lookups'
PREVIOUS=('headline','structured')
KINDS=('exact',*PREVIOUS,*WRITES)
DATA=('key','i','body','time','name','issuer','source')
PAYLOAD=(*DATA,'family',*VERSION)


def slot(mode,j):return mode+'@'+str(j)


def names(t,s):
    return [slot(mode,j)for j in range(len(topics(t,s)))for mode in KINDS]+list(BROAD)


@lru_cache(14)
def menu(t,s):
    written_=decoded(s)[t]
    items={}
    for j,d in enumerate(topics(t,s)):
        language=written_[str(j)]
        texts=dict(headline=('search',d['title']),structured=('search',description(d)),**language)
        for mode in (*PREVIOUS,*WRITES):items[slot(mode,j)]=texts[mode]
    return items


def materials(s):
    for t in TASKS:
        for status,q in menu(t,s).values():
            if status=='search':yield query(q)
        for name,work in decoded(s)[t].items():
            if 'v'not in name:continue
            for status,q in work.values():
                if status=='search':yield query(q)


def tag(s):return 'replicated_topics_'+s


def embedded(s):return META/(tag(s)+'.json')


def settings(s):
    return dict(code=sha(Path(__file__)),policy=sha(Path(value_relay.__file__)),decisions=sha(archive(s)),
          text=sha(written(s)),stage=s,seed=SEED,seeds=list(SEEDS))


def embed(s,physical):
    assert physical in (0,1)
    # On ustc, physical 0/1 correspond to logical 2/3. The loader checks model and UUID before embedding.
    with storage():vi.ingest(tag(s),materials(s),physical,settings(s))


def token(t,s):return BASE/s/(t+'.json')


def spec(t,s):
    return dict(plan=settings(s),inputs=sha(stamp(s)),embedded=sha(embedded(s)),task=t,
        code=[sha(Path(k.__file__))for k in (value_transfer,value_revision,value_predicates)],
        prior=sha(task(t,s))if task(t,s).exists()else None)


def cached(t,s,z,old):
    def answer(a,i,j):
        return dict(article=a['doc'][i,j],published=a['time'][i,j],body=a['passage'][i,j],status=a['status'][i,j])
    revisions=task(t,s).exists()
    if revisions:
        _,a,defs,_=prior(t,s)
        _,op=changed(t,z)
        first=sum(d['arm'].startswith('early.')for d in defs)
    for i,(extra,dynamic)in enumerate(zip(historical(t,s,z),offers_new(t,s,z),strict=True)):
        result={q:answer(old,i,j)for j,q in enumerate([*extra.values(),*dynamic.values()])}
        if revisions:result.update({q:answer(a,i,j+first)for j,q in enumerate(op[i].values())})
        yield result


def addresses(t,s,z,i,db):
    uid=z['ids'][i]
    docs={k:(u,h)for k,u,h,x in latest(db,uid)}
    answers={}
    for j,d in enumerate(topics(t,s)):
        offer=docs.get(tuple(d['key']))
        if offer:
            u,h=offer;r=db['docs'][u]
            assert r['ts']<z['times'][i]and any(signature(section(r,p))==h for p in range(len(r['ranges'])))
            hit=dict(article=u,body=h,published=r['ts'],status='search')
        else:hit=dict(article='',body='',published=0,status='empty')
        answers[slot('exact',j)]=hit
    return answers


def additional(t,s,z,d,new,db):
    # Reuse measured response tensors byte for byte, even when the new query is completely different.
    known={(i,key,b):j for j,(i,key,b)in enumerate(zip(d['i'],d['key'],d['body'],strict=True))}
    missing={}
    access=np.full(new['doc'].shape,-1,int)
    for i,j in zip(*np.where(new['doc']!='')):
        code=i,new['doc'][i,j],new['passage'][i,j]
        if code in known:access[i,j]=known[code]
        else:missing.setdefault(code,[]).append(j)
    extra={}
    if missing:
        minimal=np.zeros_like(new['doc'])
        for (i,k,b),positions in missing.items():minimal[i,positions[0]]=k
        selected=dict(new,doc=minimal)
        records,idx,_=compact(z,selected,db)
        assert len(records)==len(missing)
        extra={k:np.array([r[k]for r in records])for k in DATA}
        with patch.object(value_transfer,'load',return_value=(z,None,None,extra)):
            evaluated=value_transfer.compute(t,s)[0]
        extra.update({k:evaluated[k]for k in ('family',*VERSION)})
        for (i,k,b),positions in missing.items():
            j=idx[i,positions[0]]
            assert j>=0 and records[j]['key']==k and records[j]['body']==b
            access[i,positions]=len(d['i'])+j
    assert np.array_equal(access>=0,new['doc']!='')
    return access,extra


def collect(t,s,db,engine):
    z,old,_,d,views=effects(t,s)
    fixed=menu(t,s)
    options=decoded(s)[t]
    order=names(t,s)
    n=len(z['ids']);charged=novel=0
    rows=[]
    for i,((a,b),cache)in enumerate(zip(leaders(z),cached(t,s,z,old),strict=True)):
        args={**fixed,**options[str(a)+'v'+str(b)]}
        inverse={q:k for k,q in args.items()if q not in cache}
        work={tag:q for q,tag in inverse.items()}
        r=db['views'][z['ids'][i]]
        if work:
            hits=engine.find(r,work)
            validate(r,db,hits,work)
            cache.update({q:hits[name]for q,name in inverse.items()})
        results={**addresses(t,s,z,i,db),**{k:cache[v]for k,v in args.items()}}
        assert set(results)==set(order)
        rows.append([results[k] for k in order])
        charged+=sum(q[0]=='search'for q in set(args.values()))
        novel+=sum(q[0]=='search'for q in inverse)
    new={k:np.array([[v[r]for v in row]for row in rows])for k,r in
         [('doc','article'),('time','published'),('passage','body'),('status','status')]}
    access,extra=additional(t,s,z,d,new,db)
    record=dict(task=t,s=s,unique=charged,new=novel,reused=charged-novel,new_readings=len(extra.get('i',())),
             n=n,m=len(order))
    return dict(ids=z['ids'],order=order,access=access,**new,**{'extra_'+k:v for k,v in extra.items()}),record


def run(s):
    check()
    with storage():vi.check_vectors(materials(s),embedded(s))
    db=expanded()
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql,patch.object(initial,'file_at',lifetime):
        engine=Retriever(db['docs'],Vectors(sql))
        for t in TASKS:
            note=token(t,s);f=note.with_suffix('.npz');cfg=spec(t,s)
            if not note.exists():
                assert not (OUT/'frozen.json').exists()
                tic=monotonic()
                data,summary=collect(t,s,db,engine)
                publish(note,dict(spec=cfg,summary=summary,sha=store(f,data),utc=utc(),seconds=monotonic()-tic))
            r=read(note)
            assert r['spec']==cfg and r['sha']==sha(f)
            print(utc(),r['summary'],round(r['seconds'],1))


@lru_cache(14)
def load(t,s):
    note=token(t,s);f=note.with_suffix('.npz')
    r=read(note)
    assert r['spec']==spec(t,s) and r['sha']==sha(f)
    z,_,_,d,m=effects(t,s)
    with np.load(f,allow_pickle=False)as fp:b=dict(fp)
    base={k:d[k] for k in DATA}|{k:m[k] for k in ('family',*VERSION)}
    full={k:np.concatenate([v,b['extra_'+k]])if 'extra_'+k in b else v for k,v in base.items()}
    np.testing.assert_array_equal(b['ids'],z['ids'])
    np.testing.assert_array_equal(b['order'],names(t,s))
    idx=b['access']
    assert np.array_equal(idx>=0,b['doc']!='')and (b['time']<z['times'][:,None]).all()
    for k,v in [('key','doc'),('body','passage'),('time','time')]:
        np.testing.assert_array_equal(full[k][idx[idx>=0]],b[v][idx>=0])
    return z,b,full


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    p.add_argument('job',choices=('embed','search'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job=='embed':embed(a.stage,a.physical)
    else:run(a.stage)
