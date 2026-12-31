"""Search the second catalogue. A fixed tool takes arbitrary English, one request and one returned passage."""
from value_data import (OUT,CACHE,SEED,SEEDS,TASKS,PARTS,Path,np,read,publish,sha,digest,utc,monotonic,
                         Counter,defaultdict,table,ArgumentParser,lru_cache)
from value_books import catalogue,RECORD,ROOT,check
from value_index import (queries,load,META,storage,query,vi,signature,vector_text,section,PROMPTS,tag)
from value_retrieve import Retriever
from value_sources import save
from value_offers import search_requests,prompt,AUTOMATIC
from replay_data import ready,flock,LOCK_EX,LOCK_NB
import replay_retrieve as initial
from unittest.mock import patch
import value_read as reader
import value_extend as extension
from contextlib import contextmanager

BASE='standard'
EXPANSION='dated_publications'
LIST=META/(EXPANSION+'.json')


def materials():
    for doc in catalogue()['extra'].values():
        for j in range(len(doc['ranges'])):yield vector_text(doc,j)
    # Prompt is constant for a question and does not depend on outcomes, responses or time.
    seen=set()
    for _,args in queries('fit',False):
        text=query(prompt(args))
        if text not in seen:
            seen.add(text)
            yield text


def signature_of():
    return dict(supplement=sha(RECORD),code=sha(Path(__file__)),model=vi.EMB.name,seed=SEED,
              requests=sha(Path(__import__('value_offers').__file__)))


def embed(gpu):
    assert gpu in (0,1)
    with storage():vi.ingest(EXPANSION,materials(),gpu,signature_of())


def leads(stage,policy):
    if policy==BASE:
        for uid,args in queries(stage):yield uid,search_requests(args)
    else:yield from extension.requests(stage,policy)


def contract(stage,policy):
    prior=[sha(META/(tag(stage,k)+'.json'))for k in ('docs','queries')]
    q=None if policy==BASE else sha(extension.listing(stage,policy))
    return dict(archive=signature_of(),snapshot=sha(LIST),main=prior,mode=policy,stage=stage,
         request=digest(list(leads(stage,policy))),new=q,rank=sha(Path(initial.__file__)),
         budget=dict(query=1,passage=1,characters=1500))


def addition(stage,policy):
    assert read(LIST)['spec']['training']==signature_of()
    bank=load(stage)
    bank.update(load(stage,'queries'))
    with storage():
        bank.update(vi.check_vectors(materials(),LIST))
        if policy!=BASE:
            mark=extension.listing(stage,policy)
            assert read(mark)['spec']['training']==extension.vector_spec(stage,policy)
            bank.update(vi.check_vectors(extension.vector_inputs(stage,policy),mark))
    return bank


def output(stage,policy):return ROOT/'search'/stage/policy/'hits.json'


def evidence(stage,policy):return ROOT/'search'/stage/policy/'reader.json'


def approved(r,d):
    # Every new validity view stores the exact target interval and originates in one audited candidate list.
    assert d['uid'] in r['items']
    check(r,d)
    if d['stream']=='announced':assert d['explicit']>0
    if d['stream']=='point':assert r['cut']-d['ts']<=86400
    return True


def lifetime(doc):
    if doc['stream']=='announced':
        return doc['interval'][1]-doc['ts']
    return lifetime_prior(doc)


lifetime_prior=initial.file_at


def verify(view,docs,entry,args):
    assert entry['id']==view['id'] and entry['queries']==digest(args)
    for k,hit in entry['hits'].items():
        if not hit['article']:
            assert args[k][0]!='search' or not view['items']
            continue
        d=docs[hit['article']]
        assert approved(view,d) and hit['published']==d['ts'] and args[k][0]=='search'
        assert signature(section(d,hit['passage']))==hit['body']


def results(stage,policy):
    spec=contract(stage,policy)
    path=output(stage,policy)
    assert ready(path,spec)
    data=read(path)
    assert data['digest']==digest(data['rows'])
    return data['rows']


def search(stage,policy):
    start=monotonic()
    spec=contract(stage,policy)
    path=output(stage,policy)
    if ready(path,spec):
        results(stage,policy)
        return
    assert not (OUT/'frozen.json').exists()
    db=catalogue()
    index=addition(stage,policy)
    retriever=Retriever(db['docs'],index)
    directory=CACHE/'dated_search'/digest(spec)
    frozen=None
    if policy!=BASE:
        frozen={uid:dict(zip(args.values(),(old['hits'][k]for k in args),strict=True))
            for (uid,args),old in zip(leads(stage,BASE),results(stage,BASE),strict=True)}
    saved=[];stats=defaultdict(Counter);opened=0;reused=0
    with patch.object(initial,'file_at',lifetime):
        for j,(uid,args) in enumerate(leads(stage,policy)):
            r=db['views'][uid]
            assert stage==r['part']
            known={} if frozen is None else dict(frozen[uid])
            todo={value:key for key,value in args.items()if value not in known}
            if todo:
                batch=directory/(digest([uid,args])+'.json')
                if not batch.exists():
                    save(batch,retriever.find(r,{key:value for value,key in todo.items()}))
                payload=read(batch)
                for value,key in todo.items():known[value]=payload[key]
            item=dict(id=uid,queries=digest(args),hits={k:known[v]for k,v in args.items()})
            verify(r,db['docs'],item,args)
            for k,h in item['hits'].items():
                stream=db['docs'][h['article']]['stream'] if h['article'] else h['status']
                stats[r['task'],k][stream]+=1
            saved.append(item)
            opened+=len(todo);reused+=len(args)-len(todo)
            if not j%256:print(utc(),stage,policy,j,round(monotonic()-start,2))
    rows=[dict(task=t,label=k,stream=s,n=v)for (t,k),tally in stats.items()for s,v in tally.items()]
    count=table(path.with_suffix('.csv'),rows)
    publish(path,dict(spec=spec,rows=saved,digest=digest(saved),matched=count,new=opened,reused=reused,
            seconds=monotonic()-start,utc=utc()))


def consume(stage,policy,physical,extra=(),inspect=False):
    prior=[reader.path(stage)]
    if policy!=BASE:prior.append(evidence(stage,BASE))
    prior.extend(extra)
    info=dict(base=reader.spec(stage,output(stage,policy)),prior=[sha(a)for a in prior],route=sha(Path(__file__)))
    entries=results(stage,policy)
    db=catalogue()
    for (uid,args),item in zip(leads(stage,policy),entries,strict=True):verify(db['views'][uid],db['docs'],item,args)
    with (CACHE/('read_'+stage+'.lock')).open('a+')as lock,patch.multiple(reader,archive=catalogue,admit=approved):
        flock(lock,LOCK_EX|LOCK_NB)
        reader.read_all(stage,physical,inspect,evidence(stage,policy),info,entries,prior)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=['add','search','read','count'])
    p.add_argument('--stage',choices=PARTS,default='cal')
    p.add_argument('--policy',default=BASE)
    p.add_argument('--prior',nargs='*',default=[])
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.action=='add':embed(a.physical)
    elif a.action=='count':
        print(len(set(signature(v)for v in materials())))
    elif a.action=='search':search(a.stage,a.policy)
    else:
        consume(a.stage,a.policy,a.physical,[extension.reading(a.stage,m)for m in a.prior],inspect=a.physical is None)
