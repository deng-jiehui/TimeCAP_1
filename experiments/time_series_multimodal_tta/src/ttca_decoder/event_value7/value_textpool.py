"""Shared retrieval and vector inputs for all free-form news, numeric announcements and text-only controls."""
from value_ground import (BASE,raw,ALL,book,DB,INDEX,PARTS,TASKS,Path,read,publish,sha,digest,queries,
         initial,lifetime,storage,vi,Retriever,Vectors,patch,sqlite3,closing,verify,table,OUT,monotonic,utc,
         lru_cache,Counter,defaultdict,ArgumentParser,arrays,META,SEED,store,proposed,parent,SEEDS,
         np,SPEC,signature,section,agents)
from value_debate import (DONE,OPEN,STYLES,dynamic,questions,all_queries,lessons_for,clean)
from value_syllabus import domain
from value_index import query,vector_text
from value_widen import EMBED,MARK
import value_debate,value_ground

TAG='free_text_and_headers'
VECTOR=META/(TAG+'.json')
DIRECT=BASE/'direct'
MATCHES=('history','target','initial','different','public')
SETTINGS=dict(limit=1500,reads=1)


def header(d):
    text=clean(d['title'])
    return text or clean(d['issuer']) or 'Untitled'


def materials(db):
    # Body text is already present in the immutable index. Only new proposals or missing headlines incur GPU cost.
    for text in all_queries():yield query(text)
    for d in db['docs'].values():yield header(d)


def embedding():
    return dict(source=sha(Path(__file__)),public=sha(INDEX),supplement=sha(EMBED),earlier=sha(MARK),
          writing=sha(DONE),seed=SEED)


def embed(physical):
    db=book()
    if physical is None:
        print('unique headers & queries',len(set(materials(db))))
        return
    with storage():vi.ingest(TAG,materials(db),physical,embedding())


def description(t):
    out=[]
    for key,(status,phrase)in questions(t).items():
        mode,j=key.rsplit('_',1)
        d=lessons_for(t)[int(j)]
        out.append(dict(mode=mode,arm=key,goal=int(j),decision=d['focus'],family=d['family'],
                 score=1.,request=phrase,status=status))
    for key in (*OPEN,*MATCHES):
        out.append(dict(mode=key,arm=key,goal=-1,decision=-1,family='',score=1.,request='',status='dynamic'))
    return out


def receipt(stage):return DIRECT/stage/'control.json'


def parameters(stage):
    return dict(stage=stage,seed=SEED,vectors=sha(VECTOR),model=embedding(),initial=sha(parent(stage)),
           strategy=sha(Path(value_debate.__file__)),family=sha(Path(value_ground.__file__)),
           settings=SETTINGS)


@lru_cache(4)
def common(stage):
    return dict(queries('fit' if stage=='early'else stage))


def offers(t,stage,z):
    base=common(stage)
    for uid,custom in zip(z['ids'],dynamic(t,z),strict=True):
        yield {**questions(t),**custom,**{k:base[uid][k]for k in MATCHES}}


def vector_fields(db,article,body):
    names=['full','title','publisher','family']
    out={name:[] for name in names}
    cache={}
    for key,content in zip(article.ravel(),body.ravel(),strict=True):
        if not key:
            vals=('','','','')
        elif (key,content)in cache:vals=cache[key,content]
        else:
            d=db['docs'][key]
            js=[i for i in range(len(d['ranges']))if signature(section(d,i))==content]
            assert js
            j=js[0]
            assert 0<len(section(d,j))<=SETTINGS['limit']
            vals=(signature(vector_text(d,j)),signature(header(d)),str(d['issuer']),str(domain(d)))
            cache[key,content]=vals
        for k,v in zip(names,vals,strict=True):out[k].append(v)
    return {k:np.array(v).reshape(article.shape)for k,v in out.items()}


def lookups(t,stage,db,engine):
    z,a,defs=raw(t,stage)
    ids=z['ids']
    current=[x['arm']for x in description(t)]
    rows=[];cost=total=0
    keys=[x['arm']for x in defs]
    for i,(uid,args) in enumerate(zip(ids,offers(t,stage,z),strict=True)):
        assert list(args)==current
        prior={**proposed(t),**common(stage)[uid]}
        assert keys==list(prior)
        index={q:j for j,q in enumerate(prior.values())}
        # Never issue a request twice if the same origin and same archive already contain its result.
        unique={q:k for k,q in args.items()if q not in index}
        new={k:q for q,k in unique.items()}
        r=db['views'][uid]
        assert r['task']==t and r['cut']==z['times'][i]
        found=engine.find(r,new) if new else {}
        verify(db,r,dict(id=uid,queries=digest(new),hits=found),new)
        row={}
        for name,value in args.items():
            if value in index:
                j=index[value]
                row[name]=dict(article=a['doc'][i,j],body=a['passage'][i,j],
                           published=a['time'][i,j],status=a['status'][i,j])
            else:row[name]=found[unique[value]]
        rows.append(row)
        cost+=sum(op=='search'for op,text in new.values())
        total+=sum(op=='search'for op,text in set(args.values()))
    d=arrays(current,rows,ids)
    f=vector_fields(db,d['article'],d['body'])
    return dict(**d,**f),dict(task=t,stage=stage,origins=len(rows),n=len(current),all=total,new=cost,
                    hits=len(set(d['body'].ravel())-{''}),reuse=total-cost)


def search(stages):
    if all(receipt(s).is_file()for s in stages):
        for stage in stages:load_stage(stage)
        return
    assert not (OUT/'frozen.json').exists()
    assert read(VECTOR)['spec']['training']==embedding()
    db=book()
    with storage():vi.check_vectors(materials(db),VECTOR)
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql,patch.object(initial,'file_at',lifetime):
        engine=Retriever(db['docs'],Vectors(sql))
        for stage in stages:
            start=monotonic()
            spec=parameters(stage)
            f=receipt(stage)
            if f.exists():
                load_stage(stage)
                continue
            files={};usage=[]
            for t in TASKS:
                loc=f.parent/(t+'.npz');rec=loc.with_suffix('.json')
                if rec.exists():
                    check=read(rec)
                    assert check['spec']==spec and check['digest']==sha(loc)
                    counts=check['counts']
                else:
                    data,counts=lookups(t,stage,db,engine)
                    publish(rec,dict(spec=spec,digest=store(loc,data),counts=counts))
                files[t]=sha(loc)
                usage.append(counts)
                print(stage,t,counts['new'],counts['reuse'],counts['hits'],round(monotonic()-start,1))
            publish(f,dict(spec=spec,files=files,usage=table(f.parent/'costs.csv',usage),
                        seconds=monotonic()-start,utc=utc()))


def load_stage(stage):
    f=receipt(stage);manifest=read(f)
    assert manifest['spec']==parameters(stage)
    for t in TASKS:assert sha(f.parent/(t+'.npz'))==manifest['files'][t]


@lru_cache(28)
def obtain(t,stage):
    f=receipt(stage)
    p=f.parent/(t+'.npz')
    r=read(f)
    assert r['spec']==parameters(stage) and r['files'][t]==sha(p)
    with np.load(p,allow_pickle=False)as bundle:data=dict(bundle)
    z=raw(t,stage)[0]
    np.testing.assert_array_equal(z['ids'],data['ids'])
    assert (data['published']<z['times'][:,None]).all()
    defs=description(t)
    assert [d['arm']for d in defs]==list(data['arms'])
    a={k:data[u]for k,u in dict(doc='article',passage='body',status='status',time='published',
        actual='family',full='full',title='title',publisher='publisher').items()}
    return z,a,defs


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('method',choices=('embed','search'))
    p.add_argument('--stages',choices=ALL,nargs='+',default=list(ALL[:3]))
    p.add_argument('--physical',choices=(0,1),type=int)
    args=p.parse_args()
    if args.method=='embed':embed(args.physical)
    else:search(args.stages)
