"""Run identical one-query, one-passage historical tools. No routing decision here."""
from value_data import (CACHE,OUT,PARTS,Path,sha,read,digest,publish,utc,Counter,monotonic,table,
        ArgumentParser,SEED,lru_cache,defaultdict,targets)
from value_index import (META,tag,TOPICS,PROMPTS,load,queries,signature,section)
from value_archive import archive,MARK,admit
from replay_data import ready,flock,LOCK_EX,LOCK_NB
from replay_retrieve import Retriever
from value_sources import save
import json

BASE=OUT/'search'


def output(stage):return BASE/stage/'hits.json'


def contract(stage):
    return dict(vectors={k:sha(META/(tag(stage,k)+'.json'))for k in ('docs','queries')},
              code=sha(Path(__file__)),seed=SEED,corpus=sha(MARK),
              tool='passage embedding + 0.2 normalized BM25 - 0.04 log1p(days)',
              budget=dict(queries=1,documents=1,passages=1,characters=1500))


@lru_cache(None)
def records(stage):
    p=output(stage)
    assert ready(p,contract(stage))
    rec=read(p)
    assert rec['digest']==digest(rec['rows']) and len(rec['rows'])==sum(1 for _ in targets(stage))
    return rec['rows']


def check(view,docs,results,requests):
    for label,d in results.items():
        status,text=requests[label]
        if not d['article']:
            assert not view['items'] or status!='search'
            continue
        key=d['article']
        assert key in view['items'] and status=='search' and text
        row=docs[key]
        assert admit(view,row) and row['ts']==d['published']
        assert signature(section(row,d['passage']))==d['body']


def run(stage):
    start=monotonic()
    if output(stage).exists():
        print('verified',stage,len(records(stage)))
        return
    assert not (OUT/'frozen.json').exists()
    base=contract(stage)
    db=archive()
    docs=db['docs']
    vectors=load(stage)
    vectors.update(load(stage,'queries'))
    finder=Retriever(docs,vectors)
    folder=CACHE/'hits'/digest(base)
    counts=defaultdict(Counter)
    result=[]
    for j,(uid,args) in enumerate(queries(stage)):
        r=db['views'][uid]
        assert r['part']==stage
        path=folder/(str(j//128)+'.json')
        if j%128==0:
            partial=read(path) if path.exists() else []
            pack=[]
        if partial:
            rec=partial[j%128]
            assert rec['id']==uid and rec['queries']==digest(args)
            hits=rec['hits']
        else:
            hits=finder.find(r,args)
            rec=dict(id=uid,queries=digest(args),hits=hits)
        check(r,docs,hits,args)
        if not j%256:
            for label in args:
                assert hits[label]==finder.find(r,{label:args[label]})[label]
        pack.append(rec)
        result.append(rec)
        if (j+1)%128==0:
            if not partial:save(path,pack)
            print(utc(),stage,j+1,round(monotonic()-start,2))
        for label,h in hits.items():
            stream=docs[h['article']]['stream']if h['article'] else h['status']
            counts[r['task'],label][stream]+=1
    tab=[dict(task=t,arm=label,stream=stream,n=c)for (t,label),bucket in counts.items()for stream,c in bucket.items()]
    dest=BASE/stage/'sources.csv'
    if not dest.exists():table(dest,tab)
    publish(output(stage),dict(spec=base,rows=result,digest=digest(result),utc=utc(),
                 coverage=sha(dest),seconds=monotonic()-start))
    print('stored',stage,len(records(stage)))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PARTS)
    opt=p.parse_args()
    with (CACHE/('search_'+opt.stage+'.lock')).open('a+') as fp:
        flock(fp,LOCK_EX|LOCK_NB)
        run(opt.stage)
