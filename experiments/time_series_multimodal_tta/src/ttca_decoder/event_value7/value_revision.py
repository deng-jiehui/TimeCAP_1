"""Replay settled query edits on the same documents without a second charge for duplicate lookups."""
from value_seekindex import (TASKS,SEED,SEEDS,OUT,Path,sha,read,publish,table,monotonic,utc,digest,Counter,
        lru_cache,ArgumentParser,np,DB,closing,query,sqlite3,Vectors,Retriever,initial,lifetime,patch,
        storage,vi,META,AREA,expanded,check,store,arrays,FREE,historical,offers_new,prompts,validate,
        mark,embedding)
from value_journal import (spec as settings,WRITING,ROOT,evolve,leaders,LEVELS,CHALLENGE)
from value_seek import request,w,FAMILIES
from value_response import compact
from value_anchor import fixed,DEPLOY,token,recode
import value_anchor,value_seekindex

TAG='reviewed_questions'
PAGES=META/(TAG+'.json')
FIELDS=('i','key','body','topic','time','source','name','issuer','one','one_ok','one_observed')


@lru_cache(1)
def replies():
    r=read(WRITING)
    work,mapping=request({t:evolve(t)for t in TASKS})
    assert r['spec']==settings()and r['mapping']==mapping and set(work)==set(r['checked'])
    assert digest(r['checked'])==r['identity']
    for k,raw in r['results'].items():assert tuple(r['checked'][k])==w.decode(raw)
    return {t:{j:{tag:tuple(r['checked'][k])for tag,k in d.items()}for j,d in items.items()}
            for t,items in mapping.items()}


def questions():
    for rows in replies().values():
        for work in rows.values():
            for status,phrase in work.values():
                if status=='search':yield query(phrase)


def changed(t,z):
    menu,common=prompts(t,'fit')
    all_=replies()[t]
    for d in list(menu):
        if d['mode']!='informed':continue
        for tag in LEVELS:
            name=tag+'@'+str(d['goal'])
            answer=all_[str(d['goal'])][tag]
            menu.append(dict(d,arm=name,mode=tag,status=answer[0],request=answer[1]))
            common[name]=answer
    for tag in CHALLENGE:
        menu.append(dict(arm=tag,mode=tag,status='dynamic',request='',topic=None,goal=-1,decision=-1,
                         family='',score=1.))
    rows=[]
    for (i,j),initial_ in zip(leaders(z),offers_new(t,'fit',z),strict=True):
        values=all_[str(i)+'v'+str(j)]
        rows.append({**initial_,**common,**values})
    return menu,rows


def agenda():
    return dict(code=sha(Path(__file__)),receipts=sha(WRITING),parent=settings(),
                stage='fit',seed=SEED,model=sha(embedding('fit')))


def task(t,s):return ROOT/s/(t+'.json')


def schema(t,s):
    return dict(program=agenda(),input=sha(mark(s)),answers=sha(token(t,s)),revisions=sha(PAGES),
        reader=sha(Path(value_anchor.__file__)),lookup=sha(Path(value_seekindex.__file__)),stage=s,task=t)


def additional(z,returned,old,t,db):
    known={(i,k,b):j for j,(i,k,b)in enumerate(zip(old['i'],old['key'],old['body'],strict=True))}
    assert len(known)==len(old['i'])
    idx=np.full(returned['article'].shape,-1,int)
    missing={}
    for i,j in zip(*np.where(returned['article']!=''),strict=True):
        ident=(i,returned['article'][i,j],returned['body'][i,j])
        if ident in known:idx[i,j]=known[ident]
        else:missing.setdefault(ident,[]).append(j)
    chunk={k:old[k][:0] for k in FIELDS}
    if missing:
        subset=np.zeros_like(returned['article'])
        for (i,key,b),cols in missing.items():subset[i,cols[0]]=key
        docs,access,_=compact(z,dict(doc=subset,time=returned['published'],passage=returned['body']),db)
        assert len(docs)==len(missing)
        chunk={k:np.array([r[k]for r in docs])for k in FIELDS[:-3]}
        chunk.update(recode(t,z,chunk,('one',)))
        for (i,k,b),cols in missing.items():
            j=access[i,cols[0]]
            assert j>=0 and docs[j]['key']==k and docs[j]['body']==b
            idx[i,cols]=len(known)+j
    assert np.array_equal(idx>=0,returned['article']!='')
    return dict(access=idx,**chunk)


def extra(t,s,db,engine):
    z,old,defs,d=fixed(t,s)
    menu,proposals=changed(t,z)
    order=[v['arm']for v in menu]
    rows=[];cost=0;asked=0;traces=[]
    for i,(uid,prior,current,work)in enumerate(zip(z['ids'],historical(t,s,z),offers_new(t,s,z),
                                                    proposals,strict=True)):
        raw_={'early.'+k:v for k,v in prior.items()}|current
        assert list(raw_)==[v['arm']for v in defs] and list(work)==order
        saved={q:dict(article=old['doc'][i,j],body=old['passage'][i,j],published=old['time'][i,j],
                       status=old['status'][i,j])for j,q in enumerate(raw_.values())}
        unique={q:k for k,q in work.items()if q not in saved}
        new={k:q for q,k in unique.items()}
        view=db['views'][uid]
        hits=engine.find(view,new)if new else {}
        if new:validate(view,db,hits,new)
        saved.update({q:hits[k]for q,k in unique.items()})
        rows.append({k:saved[q]for k,q in work.items()})
        traces.append(digest(work))
        cost+=sum(q[0]=='search'for q in unique)
        asked+=sum(q[0]=='search'for q in set(work.values()))
    data=arrays(order,rows,z['ids'])
    add=additional(z,data,d,t,db)
    info=dict(task=t,stage=s,rows=len(rows),questions=len(order),added=cost,reused=asked-cost,
              n_fresh=len(add['i']),seen=len(d['i']))
    return dict(traces=traces,**data,**{'reading_'+k:v for k,v in add.items()}),info


def collect(s,db,engine):
    for t in TASKS:
        tic=monotonic()
        fixed(t,s)
        note=task(t,s);file=note.with_suffix('.npz')
        cfg=schema(t,s)
        if not note.exists():
            assert not (OUT/'frozen.json').exists()
            data,counts=extra(t,s,db,engine)
            publish(note,dict(spec=cfg,values=store(file,data),counts=counts,utc=utc(),seconds=monotonic()-tic))
        r=read(note)
        assert r['spec']==cfg and sha(file)==r['values']
        print(utc(),r['counts'],round(monotonic()-tic,1))


@lru_cache(21)
def lookup(t,s):
    if s=='fit':return fixed(t,s)
    note=task(t,s);file=note.with_suffix('.npz')
    r=read(note)
    assert r['spec']==schema(t,s)and sha(file)==r['values']
    z,a,defs,d=fixed(t,s)
    menu,offers=changed(t,z)
    with np.load(file,allow_pickle=False)as f:data=dict(f)
    np.testing.assert_array_equal(data['ids'],z['ids'])
    np.testing.assert_array_equal(data['arms'],[v['arm']for v in menu])
    np.testing.assert_array_equal(data['traces'],[digest(v)for v in offers])
    first=sum(v['arm'].startswith('early.')for v in defs)
    joined={k:np.column_stack([a[k][:,:first],data[v]])for k,v in
                zip(('doc','time','passage','status'),('article','published','body','status'),strict=True)}
    refs=np.column_stack([d['access'][:,:first],data['reading_access']])
    rec={k:np.concatenate([d[k],data['reading_'+k]])for k in FIELDS}
    assert (joined['time']<z['times'][:,None]).all()and np.array_equal(refs>=0,joined['doc']!='')
    np.testing.assert_array_equal(rec['key'][refs[refs>=0]],joined['doc'][refs>=0])
    return z,joined,defs[:first]+menu,dict(rec,access=refs)


def search(s):
    check()
    with storage():vi.check_vectors(questions(),PAGES)
    db=expanded()
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql,patch.object(initial,'file_at',lifetime):
        collect(s,db,Retriever(db['docs'],Vectors(sql)))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('embed',*DEPLOY))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage=='embed':
        assert a.physical in (0,1)
        # On ustc, physical 0/1 map to logical 2/3. The loader checks UUID and 3090 before use.
        with storage():vi.ingest(TAG,questions(),a.physical,agenda())
    else:search(a.stage)
