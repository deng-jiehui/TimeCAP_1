"""Append a policy to the locked archive. Reuse exact queries, vectors and reader prompts."""
from value_data import (OUT,CACHE,SEEDS,TASKS,targets,read,sha,publish,digest,Path,np,
              utc,monotonic,ArgumentParser,lru_cache,Counter)
from value_index import (META,DB,signature,load,storage,vi,query,queries,tag)
from value_archive import archive,MARK
from value_retrieve import Retriever,records,check,contract
from value_panel import batch,assemble,check_arrays
from replay_data import ready,flock,LOCK_NB,LOCK_EX
from value_sources import save
from contextlib import closing
from unittest.mock import patch
import value_panel
import value_generate as gen
import value_read as reader
import sqlite3

EXTRA=OUT/'extend'


def root(stage,policy):return EXTRA/policy/stage


def manifest(stage,policy):return root(stage,policy)/'proposals.json'


def vector_id(stage,policy):return stage+'_proposals_'+policy


def listing(stage,policy):return META/(vector_id(stage,policy)+'.json')


def hits(stage,policy):return root(stage,policy)/'hits.json'


def reading(stage,policy):return root(stage,policy)/'readings.json'


def register(stage,policy,spec,ordered):
    dest=manifest(stage,policy)
    if ready(dest,spec):return
    assert not (OUT/'frozen.json').exists()
    start=monotonic()
    result=[]
    for (uid,args),(other,_) in zip(ordered,queries(stage),strict=True):
        assert uid==other
        assert all(isinstance(k,str) for k in args)
        assert all(bool(q)==(op=='search')for op,q in args.values())
        assert not result or list(args)==result[0]['order']
        result.append(dict(id=uid,args=args,order=list(args)))
    publish(dest,dict(spec=spec,rows=result,digest=digest(result),utc=utc(),seconds=monotonic()-start))


def register_model(stage,policy):
    inputs={str(s):sha(gen.file(stage,policy,s))for s in SEEDS}
    register(stage,policy,dict(model=inputs,decoder=sha(Path(gen.__file__))),gen.requests(stage,policy))


@lru_cache(None)
def requests(stage,policy):
    a=read(manifest(stage,policy))
    assert digest(a['rows'])==a['digest']
    return [(r['id'],{k:tuple(r['args'][k]) for k in r['order']}) for r in a['rows']]


def vector_inputs(stage,policy):
    for _,args in requests(stage,policy):
        for st,q in args.values():
            if st=='search':yield query(q)


def vector_spec(stage,policy):
    return dict(code=sha(Path(__file__)),manifest=sha(manifest(stage,policy)),archive=sha(MARK))


def embed(stage,policy,physical):
    assert physical in (0,1)
    with storage():
        vi.ingest(vector_id(stage,policy),vector_inputs(stage,policy),physical,vector_spec(stage,policy))


def protocol(stage,policy):
    return dict(base=contract(stage),extension=vector_spec(stage,policy),vectors=sha(listing(stage,policy)))


def retrieved(stage,policy):
    path=hits(stage,policy)
    assert ready(path,protocol(stage,policy))
    r=read(path)
    assert digest(r['rows'])==r['digest']
    return r['rows']


def search(stage,policy):
    start=monotonic()
    spec=protocol(stage,policy)
    dest=hits(stage,policy)
    if ready(dest,spec):return
    assert not (OUT/'frozen.json').exists()
    assert read(listing(stage,policy))['spec']['training']==vector_spec(stage,policy)
    raw=archive()
    vectors=load(stage)
    with storage():vectors.update(vi.check_vectors(vector_inputs(stage,policy),listing(stage,policy)))
    finder=Retriever(raw['docs'],vectors)
    directory=CACHE/'new_hits'/digest(spec)
    rows=[];reused=0;new=0
    for (uid,req),(key,frozen),old in zip(requests(stage,policy),queries(stage),records(stage),strict=True):
        assert uid==key==old['id']
        view=raw['views'][uid]
        known={v:old['hits'][k]for k,v in frozen.items()}
        todo={v:k for k,v in req.items()if v not in known}
        reused+=len(req)-len(todo)
        if todo:
            h=digest([uid,req])
            path=directory/(h+'.json')
            if not path.exists():
                save(path,finder.find(view,{k:q for q,k in todo.items()}))
            replies=read(path)
            known.update({v:replies[k]for v,k in todo.items()})
            new+=len(todo)
        output={k:known[v]for k,v in req.items()}
        check(view,raw['docs'],output,req)
        rows.append(dict(id=uid,hits=output,queries=digest(req)))
        if len(rows)%256==0:print(utc(),stage,policy,'search',len(rows),new,reused)
    publish(dest,dict(spec=spec,rows=rows,digest=digest(rows),utc=utc(),seconds=monotonic()-start,
                      new=new,reused=reused))


def consume(stage,policy,extra,physical,inspect):
    prior=[reader.path(stage),*(reading(stage,p)for p in extra)]
    source=dict(**reader.spec(stage,hits(stage,policy)),also=[sha(p)for p in prior])
    with (CACHE/('read_'+stage+'.lock')).open('a+')as lock:
        flock(lock,LOCK_NB|LOCK_EX)
        reader.read_all(stage,physical,inspect,reading(stage,policy),source,retrieved(stage,policy),prior)


@lru_cache(4)
def augment(stage,policy):
    ev=read(reading(stage,policy))
    assert ev['spec']['lookup']==sha(hits(stage,policy))
    assert digest([ev['rows'],ev['raw']])==ev['digest']
    raw=archive()
    source=iter(zip(requests(stage,policy),retrieved(stage,policy),ev['rows'],strict=True))
    out={}
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as db:
        for t in TASKS:
            z=batch(t,stage)
            items=[]
            for uid in z['ids']:
                (origin,req),rec,row=next(source)
                assert uid==origin==rec['id']==row['id'] and digest(req)==rec['queries']
                view=raw['views'][uid]
                check(view,raw['docs'],rec['hits'],req)
                with patch.object(value_panel,'PROMPTS',list(req)):
                    items.append(assemble(view,req,rec['hits'],ev,row['keys'],raw['docs'],db))
            current=dict(z)
            for k in items[0]:current[k]=np.concatenate((z[k],np.asarray([f[k]for f in items])),axis=1)
            check_arrays(current)
            out[t]=current
    assert next(source,None)is None
    return out


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=['fit','cal','review'])
    p.add_argument('policy')
    p.add_argument('task',choices=['register','embed','search','consume','verify'])
    p.add_argument('--extra',nargs='*',default=[])
    p.add_argument('--physical',type=int,choices=[0,1])
    p.add_argument('--inspect',action='store_true')
    v=p.parse_args()
    if v.task=='register':register_model(v.stage,v.policy)
    if v.task=='embed':embed(v.stage,v.policy,v.physical)
    if v.task=='search':search(v.stage,v.policy)
    if v.task=='consume':consume(v.stage,v.policy,v.extra,v.physical,v.inspect)
    if v.task=='verify':print([z['body'].shape for z in augment(v.stage,v.policy).values()])
