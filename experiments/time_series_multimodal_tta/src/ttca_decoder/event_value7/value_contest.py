"""Measure the actual passage returned by each question hypothesis, on the evolving shared index."""
from value_broadsheet import (DB,MAIN,INDEX,PARTS,TASKS,Path,read,publish,sha,digest,queries,records,
       listing,initial,lifetime,storage,vi,Retriever,Vectors,patch,sqlite3,closing,database,verify,
       table,OUT,np,monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,source_free,PRIOR,SEED)
from value_questionset import (AREA,LOCKED,WRITES,candidates,contrast,clean,SPEC)
from value_index import query,META
from value_data import save_npz
import value_broadsheet,value_questionset

TAG='contest_prompts'
EMBED=META/(TAG+'.json')
FIXED=('heading','automatic','evidence')
GENERATED=(*WRITES,'attach')
BOTH=(*FIXED,*GENERATED)
PERSIST=AREA/'history'


def alternatives(d):
    title=d['title']
    focus=contrast(d)
    target=SPEC[d['task']]['question']
    clauses=dict(heading=title,automatic=target+' '+title,
        evidence=focus+' '+title+' '+d['issuer']+' '+d['fields'][:192])
    data={k:('search',clean(v))for k,v in clauses.items()}
    for k in WRITES:data[k]=tuple(d['queries'][k])
    op,term=data['ask']
    data['attach']=(op,clean(term+' '+title)) if op=='search'else (op,'')
    return data


@lru_cache(7)
def offers(t):
    result={}
    for i,r in enumerate(candidates(t)):
        if not r['admit']:continue
        for mode,offer in alternatives(r).items():
            result[mode+'_'+str(i)]=offer
    return result


def materials():
    for t in TASKS:
        for op,text in offers(t).values():
            if op=='search':yield query(text)


def inputs():return dict(questions=sha(LOCKED),code=sha(Path(__file__)),seed=SEED,archive=sha(INDEX))


def embed(physical):
    if physical is None:
        print('distinct prompts',len(set(materials())))
        return
    with storage():vi.ingest(TAG,materials(),physical,inputs())


def receipt(stage):return PERSIST/stage/'complete.json'


def parameters(stage):
    assert read(EMBED)['spec']['training']==inputs()
    return dict(offers=inputs(),vectors=sha(EMBED),existing=sha(listing(stage,MAIN)),seed=SEED,
                policy=sha(Path(value_broadsheet.__file__)),schema=sha(Path(value_questionset.__file__)))


def logged(stage):
    entries={}
    for (uid,g),d in zip(queries(stage),records(stage,MAIN),strict=True):
        assert uid==d['id']
        entries[uid]={v:d['hits'][k]for k,v in g.items()}
    return entries


def hit_table(engine,db,uid,offers_,seen):
    r=db['views'][uid]
    missing={v:k for k,v in offers_.items()if v not in seen}
    delivered=engine.find(r,{k:v for v,k in missing.items()}) if missing else {}
    results={**seen,**{q:delivered[k]for q,k in missing.items()}}
    hits={k:results[v]for k,v in offers_.items()}
    verify(db,r,dict(id=uid,queries=digest(offers_),hits=hits),offers_)
    issued=sum(op=='search'for op,text in missing)
    return hits,issued


def arrays(names,outputs,ids):
    shape=(len(ids),len(names))
    result=dict(arms=names,ids=ids)
    for field,dtype in [('article','U100'),('body','U64'),('published',np.int64),('status','U16')]:
        raw=[row[label][field] for row in outputs for label in names]
        arr=np.asarray(raw,dtype=dtype)
        assert list(arr)==raw
        result[field]=arr.reshape(shape)
    return result


def retrieve(stage):
    f=receipt(stage)
    tic=monotonic()
    recipe=parameters(stage)
    if f.exists():
        assert read(f)['spec']==recipe
        return
    assert not (OUT/'frozen.json').exists()
    with storage():vi.check_vectors(materials(),EMBED)
    cache=logged(stage)
    db=database()
    stats=[];files={}
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql,patch.object(initial,'file_at',lifetime):
        engine=Retriever(db['docs'],Vectors(sql))
        for t in TASKS:
            dest=f.parent/(t+'.npz')
            z=source_free(t,stage,PRIOR)
            args=offers(t)
            rows=[];n=0
            for uid in z['ids']:
                hits,total=hit_table(engine,db,uid,args,cache[uid])
                rows.append(hits);n+=total
            d=arrays(list(args),rows,z['ids'])
            if dest.exists():
                with np.load(dest,allow_pickle=False)as a:
                    for k,v in d.items():np.testing.assert_array_equal(v,a[k])
                files[t]=sha(dest)
            else:files[t]=save_npz(dest,**d)
            total=sum(op=='search'for op,text in set(args.values()))*len(rows)
            stats.append(dict(task=t,n=len(rows),candidates=len(args),queries=total,reused=total-n,
                         actual=n,passages=len(set(d['body'].ravel())-{''})))
            print(utc(),stage,t,len(args),'proposals',n,'new searches',round(monotonic()-tic,1))
    publish(f,dict(spec=recipe,files=files,usage=table(f.parent/'use.csv',stats),seconds=monotonic()-tic,utc=utc()))


@lru_cache(24)
def frame(t,stage):
    f=receipt(stage)
    cfg=read(f)
    dest=f.parent/(t+'.npz')
    assert cfg['spec']==parameters(stage)and cfg['files'][t]==sha(dest)
    with np.load(dest,allow_pickle=False)as d:x=dict(d)
    z=source_free(t,stage,PRIOR)
    np.testing.assert_array_equal(z['ids'],x['ids'])
    assert list(x['arms'])==list(offers(t))
    assert np.all(x['published']<z['times'][:,None])
    return x


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=(*PARTS,'embed'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.action=='embed':embed(a.physical)
    else:retrieve(a.action)
