"""Allow evidence from actual resolved retrieval to overrule a semantic initial opinion, including overcautious ones."""
from value_contest import (DB,MAIN,INDEX,PARTS,TASKS,Path,read,publish,sha,digest,queries,records,
       listing,initial,lifetime,storage,vi,Retriever,Vectors,patch,sqlite3,closing,database,verify,
       table,OUT,np,monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,source_free,PRIOR,SEED,
       arrays,alternatives,hit_table,frame,offers,query,META,save_npz,receipt as previously)
from value_supplement import STORE,LOCK,EMBED,PROPOSALS,additions,options,readers,combined,receipt as models
from value_appear import recognize,usable,existing
from value_broadsheet import agents
from value_nearby import materials as extra
from value_data import SETUP
import value_appear,value_contest,value_supplement,value_nearby

ROOT=STORE/'study'
TAG='learned_observation_queries'
MARK=META/(TAG+'.json')
FIRST='fit'


@lru_cache(7)
def proposed(t):
    m={}
    for k,d in enumerate(options(t)):
        for name,op in alternatives(d).items():m[name+'_'+str(k)]=op
    assert all(m[k]==v for k,v in offers(t).items())
    return m


def materials():
    for t in TASKS:
        for op,s in proposed(t).values():
            if op=='search':yield query(s)


def embedding():
    return dict(parent=sha(EMBED),before=sha(LOCK),proposals=sha(PROPOSALS),script=sha(Path(__file__)))


def embed(physical):
    if physical is None:
        print(utc(),len(set(materials())),'query strings')
        return
    with storage():vi.ingest(TAG,materials(),physical,embedding())


def receipt(stage):return ROOT/stage/'retrieved.json'


def config(stage):
    old=[] if stage=='review'else [sha(previously(stage)),sha(listing(stage))]
    return dict(queries=sha(MARK),basic=sha(INDEX),extra=sha(EMBED),cases=sha(SETUP),seed=SEED,
             proposal=digest(queries(stage)),prior=old,program=sha(Path(__file__)),
             readers=[sha(Path(m.__file__))for m in (value_supplement,value_contest,value_nearby,value_appear)])


def book():
    core=database()
    addition=additions()
    docs=core['docs']|addition['docs']
    assert len(docs)==len(core['docs'])+len(addition['docs'])
    views={}
    for uid,r in core['views'].items():
        after=addition['items'][uid]
        origin={docs[x]['content']for x in r['items']}
        assert all(docs[x]['content']not in origin and docs[x]['ts']<r['cut']for x in after)
        views[uid]=dict(r,items=r['items']+after)
    return dict(docs=docs,views=views)


def reuse(t,stage):
    if stage=='review':return {}
    old=frame(t,stage)
    regular=existing(stage)
    extra=additions()['items']
    cached={}
    fixed={uid:vals for uid,vals in queries(stage)}
    for i,uid in enumerate(old['ids']):
        if extra[uid]:continue
        same={v:regular[uid][k] for k,v in fixed[uid].items()}
        for j,arm in enumerate(old['arms']):
            q=offers(t)[arm]
            same[q]={k:old[k][i,j].item()for k in ('article','body','status','published')}
        cached[uid]=same
    return cached


def request(t,stage,db,engine):
    z=source_free(t,stage,PRIOR)
    cached=reuse(t,stage)
    common=dict(queries(stage))
    n=0;count=0
    agent=proposed(t)
    name=list(agent)+list(agents(stage))
    rows=[]
    for uid in z['ids']:
        args={**agent,**common[uid]}
        assert list(args)==name
        pool=cached.get(uid,{})
        missing={v:k for k,v in args.items()if v not in pool}
        r=db['views'][uid]
        assert r['task']==t and r['part']==stage
        hits=engine.find(r,{k:v for v,k in missing.items()})
        # The prior cache itself was verified against the *same* as-of pool.
        check={k:q for q,k in missing.items()}
        verify(db,r,dict(id=uid,queries=digest(check),hits=hits),check)
        known={**pool,**{v:hits[k]for v,k in missing.items()}}
        rows.append({k:known[v]for k,v in args.items()})
        count+=sum(op=='search'for op,s in set(args.values()))
        n+=sum(op=='search'for op,s in missing)
    return arrays(name,rows,z['ids']),dict(task=t,n=len(rows),agents=len(agent),offers=count,new=n,cached=count-n)


def store(f,d):
    if f.exists():
        with np.load(f,allow_pickle=False)as old:
            for k,v in d.items():np.testing.assert_array_equal(old[k],v)
        return sha(f)
    return save_npz(f,**d)


def search(stage):
    started=monotonic()
    cfg=config(stage)
    f=receipt(stage)
    if f.exists():
        assert read(f)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    assert read(MARK)['spec']['training']==embedding()
    with storage():
        vi.check_vectors(extra(),EMBED)
        vi.check_vectors(materials(),MARK)
    db=book()
    files={};usage=[]
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql,patch.object(initial,'file_at',lifetime):
        engine=Retriever(db['docs'],Vectors(sql))
        for t in TASKS:
            path=f.parent/(t+'.npz')
            step=path.with_suffix('.json')
            if step.exists():
                old=read(step)
                assert old['spec']==cfg and sha(path)==old['file']
                stats=old['stats']
            else:
                d,stats=request(t,stage,db,engine)
                stamp=store(path,d)
                publish(step,dict(spec=cfg,file=stamp,stats=stats))
            usage.append(stats);files[t]=sha(path)
            print(utc(),stage,t,stats['new'],'new',stats['cached'],'cached',round(monotonic()-started,1))
    publish(f,dict(spec=cfg,files=files,usage=table(f.parent/'counts.csv',usage),seconds=monotonic()-started,utc=utc()))


def descriptions(t,stage):
    out=[];topics=options(t)
    for name,(op,term)in proposed(t).items():
        kind,i=name.rsplit('_',1)
        topic=topics[int(i)]
        out.append(dict(arm=name,goal=int(i),status=op,decision=topic['focus'],family=topic['kind'],
                  score=topic['score'],approved=topic['admit'],mode=kind,request=term))
    for name in agents(stage):
        out.append(dict(arm=name,goal=-1,status='dynamic',decision=-1,family='',score=1.,approved=True,
              mode=name,request=''))
    return out


def report(stage):return ROOT/stage/'processed/complete.json'


def design(stage):
    return dict(inputs=sha(receipt(stage)),code=sha(Path(__file__)),forecasts=sha(models(stage)),
                parameters=config(stage))


def process(stage):
    tic=monotonic()
    f=report(stage)
    cfg=design(stage)
    if f.exists():
        assert read(f)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    state=read(receipt(stage))
    assert state['spec']==config(stage)
    info={};coverage=[]
    book_=combined()['facts']
    for t in TASKS:
        z=source_free(t,stage,PRIOR)
        path=receipt(stage).parent/(t+'.npz')
        assert sha(path)==state['files'][t]
        with np.load(path,allow_pickle=False)as d:
            np.testing.assert_array_equal(d['ids'],z['ids'])
            defs=descriptions(t,stage)
            assert list(d['arms'])==[a['arm']for a in defs]
            data=dict(doc=d['article'],passage=d['body'],status=d['status'],time=d['published'])
        x=recognize(z,data,readers(t,stage),book_)
        related,matched=usable(x,defs,options(t))
        goal=np.array([d['family']for d in defs])
        on=(x['actual']==goal[None,:])&(x['actual']!='')
        records_=dict(**data,**x,allowed=related,matched=matched,on=on,ids=z['ids'])
        for j,d in enumerate(defs):
            coverage.append(dict(task=t,arm=d['arm'],family=d['family'],focus=d['decision'],prior=d['score'],
                    opportunities=len(z['ids']),queries=np.isin(data['status'][:,j],['search','empty']).sum(),
                    received=(data['doc'][:,j]!='').sum(),visible=(x['actual'][:,j]!='').sum(),
                    matched=on[:,j].sum(),expected=related[:,j].sum()))
        checksum=store(f.parent/(t+'.npz'),records_)
        info[t]=dict(sha=checksum,items=defs)
        print(utc(),stage,t,len(defs))
    publish(f,dict(spec=cfg,tasks=info,coverage=table(f.parent/'coverage.csv',coverage),
             seconds=monotonic()-tic,utc=utc()))


@lru_cache(22)
def panel(t,stage):
    f=report(stage);record=read(f)
    loc=f.parent/(t+'.npz')
    assert record['spec']==design(stage)and sha(loc)==record['tasks'][t]['sha']
    with np.load(loc,allow_pickle=False)as bundle:fields=dict(bundle)
    z=source_free(t,stage,PRIOR)
    np.testing.assert_array_equal(z['ids'],fields['ids'])
    assert np.all(fields['time']<z['times'][:,None])
    return z,fields,record['tasks'][t]['items']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('task',choices=('embed','search','read'))
    p.add_argument('--stage',choices=PARTS)
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.task=='embed':embed(a.physical)
    else:
        assert a.stage
        if a.task=='search':search(a.stage)
        else:process(a.stage)
