"""Change only the query on the same expanded article universe. Charge once per distinct lookup per origin."""
from value_shelf import (TASKS,SEED,SEEDS,OUT,Path,sha,read,publish,table,monotonic,utc,digest,Counter,
         lru_cache,ArgumentParser,np,DB,closing,query,sqlite3,Vectors,Retriever,initial,
         lifetime,patch,storage,vi,META,AREA,expanded,verify,check,VECTOR,signature,
         section,store,SPEC,offers,strips)
from value_unite import joint,unique,literal,combined,stamp as previous,raw,ALL
from value_textpool import MATCHES,OPEN,description,receipt,proposed,common,arrays
from value_seek import (FAMILIES,letters,topics,stamp as proposals,decoded,STAGES,topic_key)
from value_ground import verify as audit
import value_shelf,value_seek,value_textpool

SPACE=AREA/'search'
FREE=('unrestricted','trained')
BASE=('target','history','public','initial','different')
READS=1


def historical(t,s,z):
    # Preserve every prior comparison including subject-specific generated text, alternatives and titles.
    raw_=proposed(t)
    for items in offers(t,s,z):
        yield {**raw_,**items}


def descriptions(t,s):
    z,a,defs=joint(t,s)
    current=description(t)
    # The prior combined panel renumbers language topics. The current question text uses its original name.
    order=[*proposed(t),*(d['arm']for d in current)]
    assert len(order)==len(defs)and len(order)==len(set(order))
    return [dict(d,arm='early.'+key,topic=None)for d,key in zip(defs,order)]


def prompts(t,s):
    tasks=decoded(s)[t]
    data=[];texts={}
    for j,d in enumerate(topics(t,s)):
        fixed={k:('search',v)for k,v in letters(d).items()}
        row={**fixed,**tasks[str(j)]}
        for mode in FAMILIES:
            status,words=row[mode]
            key=mode+'@'+str(j)
            data.append(dict(mode=mode,arm=key,status=status,request=words,topic=list(topic_key(d)),
                goal=j,decision=d['focus'],family=d['group'],score=d['confidence']))
            texts[key]=(status,words)
    for tag in FREE:
        data.append(dict(mode=tag,arm=tag,status='dynamic',request='',topic=None,
                      goal=-1,decision=-1,family='',score=1.))
    return data,texts


def offers_new(t,s,z):
    first,basic=prompts(t,s)
    full=decoded(s)[t]
    order=np.argsort(-(z['off']+z['slope']*z['p']).mean(0),kind='stable')
    for i,j in order[:,:2]:
        yield {**basic,**full[str(i)+'v'+str(j)]}


def texts(s):
    for t in TASKS:
        _,d=prompts(t,s)
        for status,phrase in d.values():
            if status=='search':yield query(phrase)
        for tag,data in decoded(s)[t].items():
            if 'v'not in tag:continue
            for status,phrase in data.values():
                if status=='search':yield query(phrase)


def tag(s):return 'learned_timing_queries_'+s


def embedding(s):return META/(tag(s)+'.json')


def spec(s):
    return dict(seed=SEED,writer=sha(proposals(s)),tools=sha(Path(value_seek.__file__)),origin=s,
                code=sha(Path(__file__)))


def embed(s,physical):
    if physical is None:
        print(s,len(set(texts(s))))
        return
    # Physical 0/1 map to logical 2/3. The embedding loader checks the UUID and RTX 3090 before use.
    with storage():vi.ingest(tag(s),texts(s),physical,spec(s))


def mark(s):return SPACE/s/'complete.json'


def config(s):
    return dict(spec=spec(s),articles=sha(VECTOR),queries=sha(embedding(s)),previous=sha(previous(s)),
             earlier=sha(receipt(s)),code=[sha(Path(x.__file__))for x in (value_shelf,value_textpool)],
             budget=dict(documents=READS,length=1500),seeds=list(SEEDS))


def validate(r,db,results,args):
    fresh={};regular={}
    for tag,hit in results.items():
        key=hit['article']
        if key and db['docs'][key].get('origin')=='chronological record':
            d=db['docs'][key]
            assert hit['status']==args[tag][0]=='search' and hit['passage']==0 and hit['published']==d['ts']
            assert key in r['items']and verify(r,d)and hit['body']==signature(section(d,0))
            fresh[tag]=hit
        else:regular[tag]=hit
    prior={k:args[k]for k in regular}
    audit(db,r,dict(id=r['id'],queries=digest(prior),hits=regular),prior)
    assert len(fresh)+len(regular)==len(args)


def single(t,s,db,engine):
    z,prev,inventory=joint(t,s)
    old=descriptions(t,s)
    menu=old+prompts(t,s)[0]
    names=[d['arm']for d in menu]
    items=strips()[1];cost=total=0
    rows=[];hashes=[]
    for i,(uid,earlier,issued)in enumerate(zip(z['ids'],historical(t,s,z),offers_new(t,s,z),strict=True)):
        args={'early.'+k:v for k,v in earlier.items()}|issued
        assert list(args)==names
        r=db['views'][uid]
        assert r['cut']==z['times'][i]
        saved={}
        if not items.get(uid):
            for j,k in enumerate(earlier.values()):
                saved[k]=dict(article=prev['doc'][i,j],body=prev['passage'][i,j],
                             status=prev['status'][i,j],published=prev['time'][i,j])
        unique_={q:k for k,q in args.items()if q not in saved}
        new={k:q for q,k in unique_.items()}
        retrieved=engine.find(r,new)if new else {}
        validate(r,db,retrieved,new)
        by_q=saved|{q:retrieved[key]for q,key in unique_.items()}
        result={key:by_q[q]for key,q in args.items()}
        hashes.append(digest(args))
        rows.append(result)
        total+=sum(k[0]=='search'for k in set(args.values()))
        cost+=sum(k[0]=='search'for k in unique_)
    d=arrays(names,rows,z['ids'])
    stats=dict(task=t,n=len(z['ids']),arms=len(menu),unique=total,added=cost,
               reuse=total-cost,articles=len(set(d['article'].ravel())-{''}))
    return dict(**d,prompts=hashes),stats


def run(s,db,engine):
    cfg=config(s);f=mark(s)
    if f.is_file():
        assert read(f)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    tic=monotonic()
    with storage():vi.check_vectors(texts(s),embedding(s))
    files={};cost=[]
    for t in TASKS:
        q=f.parent/(t+'.npz');note=q.with_suffix('.json')
        if not note.exists():
            d,c=single(t,s,db,engine)
            publish(note,dict(spec=cfg,data=store(q,d),stats=c,utc=utc()))
        r=read(note)
        assert r['spec']==cfg and sha(q)==r['data']
        files[t]=sha(note);cost.append(r['stats'])
        print(utc(),s,t,cost[-1]['added'],cost[-1]['reuse'],round(monotonic()-tic,1))
    publish(f,dict(spec=cfg,tasks=files,cost=table(f.parent/'cost.csv',cost),utc=utc(),seconds=monotonic()-tic))


def search(stages):
    check()
    db=expanded()
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql,patch.object(initial,'file_at',lifetime):
        engine=Retriever(db['docs'],Vectors(sql))
        for s in stages:run(s,db,engine)


@lru_cache(21)
def delivered(t,s):
    f=mark(s);log=read(f);p=f.parent/(t+'.npz')
    assert log['spec']==config(s) and sha(p.with_suffix('.json'))==log['tasks'][t]
    assert sha(p)==read(p.with_suffix('.json'))['data']
    z=joint(t,s)[0]
    defs=descriptions(t,s)+prompts(t,s)[0]
    with np.load(p,allow_pickle=False)as fp:d=dict(fp)
    assert list(d['arms'])==[b['arm']for b in defs]
    np.testing.assert_array_equal(d['ids'],z['ids'])
    assert (d['published']<z['times'][:,None]).all()
    return z,dict(doc=d['article'],status=d['status'],passage=d['body'],time=d['published']),defs


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('job',choices=('embed','search'))
    p.add_argument('stages',nargs='+',choices=STAGES)
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job=='embed':
        for s in a.stages:embed(s,a.physical)
    else:search(a.stages)
