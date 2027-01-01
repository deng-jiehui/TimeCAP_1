"""Practice retrieval on earlier issue dates without opening their labels or observing tomorrow's availability."""
from value_locate import (SEED,SEEDS,TASKS,ROOT,OUT,Path,read,publish,table,sha,digest,Counter,np,
    monotonic,utc,lru_cache,ArgumentParser,topics,DEPLOY,effects,slot,KINDS,names,menu,decoded,leaders,
    token,settings,embedded,patch,closing,storage,vi,materials,expanded,initial,DB,Vectors,sqlite3,
    lifetime,Retriever,cached,addresses,validate,store,BROAD,WRITES)
from value_relay import phases,limit,note
from value_response import stamp
from value_relay import written
import value_locate

BASE=ROOT/'practice'
CHOICES=('experienced','subject')
FORMULATIONS=(*CHOICES,'headline','structured')
STYLE=('trained','aware','both','title','feedback')


def receipt(t,s,part):return BASE/s/part/(t+'.json')


def plan(t,s,part):
    return dict(stage=s,previous=part,questions=sha(written(s)),observations=sha(stamp(part)),
           inputs=sha(embedded(s)),sources=sha(note(s)),seed=SEED,code=sha(Path(__file__)),
           program=sha(Path(value_locate.__file__)),task=t)


def earlier(t,s,part,db,engine):
    z,old,_,d,m=effects(t,part)
    horizon=limit(t,s);limit_=min(horizon,limit(t,'cal')if part=='fit'else horizon)
    choose=np.flatnonzero(z['end']<limit_)
    assert len(choose)>0 and np.array_equal(choose,np.arange(len(choose)))
    fixed=menu(t,s)
    order=names(t,s);items=topics(t,s)
    words=decoded(s)[t]
    total=0;added=0
    seen=[];matched=[];attempt=[]
    for i,((a,b),copies)in enumerate(zip(leaders(z),cached(t,part,z,old),strict=True)):
        if i>=len(choose):break
        ref=addresses(t,s,z,i,db)
        prompt={**fixed,**words[str(a)+'v'+str(b)]}
        unique={q:n for n,q in prompt.items()if q not in copies}
        new={n:q for q,n in unique.items()}
        view=db['views'][z['ids'][i]]
        if new:
            hit=engine.find(view,new)
            validate(view,db,hit,new)
            copies.update({q:hit[n]for q,n in unique.items()})
        details={**ref,**{k:copies[q]for k,q in prompt.items()}}
        assert set(details)==set(order)
        ident=lambda k:(details[k]['article'],details[k]['body'])
        codes={ident(slot('exact',j)):j for j in range(len(items))if details[slot('exact',j)]['article']}
        seen.append([bool(details[n]['article'])for n in order])
        matched.append([codes.get(ident(n),-1)for n in order])
        attempt.append([details[n]['status']in ('search','empty')for n in order])
        added+=sum(q[0]=='search'for q in unique)
        total+=sum(q[0]=='search'for q in set(prompt.values()))
    assert len(matched)==len(choose)and max(z['end'][choose])<horizon
    pack=dict(order=order,ids=z['ids'][choose],clocks=z['times'][choose],
            last=z['end'][choose],seen=seen,matched=matched,attempt=attempt)
    return pack,dict(n=len(choose),questions=len(order),new=added,reuse=total-added,
           settled=int(z['end'][choose].max()),cutoff=horizon)


def run(s):
    with storage():vi.check_vectors(materials(s),embedded(s))
    db=expanded()
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql,patch.object(initial,'file_at',lifetime):
        engine=Retriever(db['docs'],Vectors(sql))
        for part in phases(s):
            for t in TASKS:
                f=receipt(t,s,part);p=f.with_suffix('.npz')
                cfg=plan(t,s,part)
                if not f.exists():
                    assert not (OUT/'frozen.json').exists()
                    tic=monotonic()
                    pack,info=earlier(t,s,part,db,engine)
                    publish(f,dict(cfg=cfg,information=info,data=store(p,pack),utc=utc(),seconds=monotonic()-tic))
                log=read(f)
                assert log['cfg']==cfg and log['data']==sha(p)
                print(utc(),part,t,log['information'],round(log['seconds'],1))
    f=BASE/s/'recovery.json'
    if not f.exists():
        rows=[]
        for t in TASKS:rows.extend(recovery(t,s)[1])
        publish(f,dict(inputs=[sha(receipt(t,s,k))for t in TASKS for k in phases(s)],
                       measurements=table(f.with_suffix('.csv'),rows),utc=utc()))


@lru_cache(14)
def prior(t,s):
    data=[]
    for stage in phases(s):
        f=receipt(t,s,stage);p=f.with_suffix('.npz')
        r=read(f)
        assert r['cfg']==plan(t,s,stage)and r['data']==sha(p)
        with np.load(p,allow_pickle=False)as src:row=dict(src)
        assert list(row.pop('order'))==names(t,s)
        data.append(row)
    merged={k:np.concatenate([r[k]for r in data])for k in data[0]}
    assert max(merged['last'])<limit(t,s)and np.all(np.diff(merged['clocks'])>=0)
    return merged


def select(rates,order=CHOICES):
    # Ties retain the most recent revision. Missing or failed queries earn no credit.
    return max(order,key=lambda c:rates[c])


@lru_cache(14)
def recovery(t,s):
    a=prior(t,s)
    index={k:i for i,k in enumerate(names(t,s))}
    out=[];rows=[]
    for j,item in enumerate(topics(t,s)):
        def matches(how):return a['matched'][:,index[slot(how,j)]]==j
        exact=int(matches('exact').sum())
        rates={key:int(matches(key).sum())for key in FORMULATIONS}
        assert all(v<=exact for v in rates.values())
        choice=select(rates)
        auto=select(rates,('structured','headline'))
        both=select(rates,FORMULATIONS)
        out.append(dict(trained=choice,aware=auto,both=both,title='headline',feedback='experienced'))
        rows.append(dict(task=t,j=j,group=item['key'][0],issuer=item['key'][1],available=exact,
                         **rates,chosen=choice,automatic=auto,both=both))
    return out,rows


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY);run(p.parse_args().stage)
