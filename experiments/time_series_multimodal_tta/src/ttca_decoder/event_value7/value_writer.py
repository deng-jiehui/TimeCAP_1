"""Generate free text before retrieval. Only missing model requests consume GPU time."""
from value_data import (OUT, CACHE, SETUP, PARTS, read, sha, digest, publish, utc, data, targets, old,
        Counter, Path, monotonic, ArgumentParser, SEED, lru_cache)
from replay_data import (Model, hardware, stamp, ready, flock, LOCK_EX, LOCK_NB, SYSTEM, REVISION, LIMIT)
import replay_writer as w
from opening import context
from unittest.mock import patch
from contextlib import ExitStack

ASK=OUT/'questions'
TAGS=w.INIT,w.ALT


def state(t,s,i):
    z=data(t)
    return context(t,z,i)+f'\nForecast interval: {stamp(z["start"][i])} through, but excluding, {stamp(z["end"][i])}.'


@lru_cache(None)
def past(tag):
    records={}
    for part in old.PARTS:
        for r in w.rows(part,tag):
            assert r['key'] not in records
            records[r['key']]=r
    return records


def file(part,tag):
    return ASK/part/(tag+'.json')


def spec(part,tag):
    return dict(base=sha(SETUP),part=part,tag=tag,writer=sha(Path(__file__)),original=sha(Path(w.__file__)),
           model=REVISION,system=digest(SYSTEM),seed=SEED,temperature=0,top_p=1,max_tokens=LIMIT,
           earlier=None if tag==w.INIT else sha(file(part,w.INIT)))


@lru_cache(None)
def rows(part,tag):
    path=file(part,tag)
    assert ready(path,spec(part,tag))
    a=read(path)
    assert len(a['rows'])==sum(1 for x in targets(part)) and a['digest']==digest(a['rows'])
    return a['rows']


def plan(part,tag):
    previous=rows(part,w.INIT) if tag==w.ALT else None
    known=past(tag)
    result=[]
    with patch.object(w,'state',state):
        for j,(t,i) in enumerate(targets(part)):
            z=data(t)
            msg=w.prompt(t,part,i,previous[j]['raw'] if previous else '')
            key=Model.key(msg,0)
            r=known.get(key)
            if r:
                assert r['id']==str(z['ids'][i]) and int(z['times'][i])==r['cut']
            elif z['source'][i].startswith('replay_'):
                raise RuntimeError(('cached request mismatch',t,i,str(z['ids'][i])))
            result.append((t,i,key,msg,r))
    return result


def generate(part,physical=None,inspect=False):
    assert read(SETUP)['eligible'] and not (OUT/'frozen.json').exists()
    folder=CACHE/'questions'
    folder.mkdir(exist_ok=True,parents=True)
    llm=None
    with ExitStack() as stack:
        lock=stack.enter_context((folder/(part+'.lock')).open('a+'))
        flock(lock,LOCK_EX|LOCK_NB)
        for tag in TAGS:
            started=monotonic()
            path=file(part,tag)
            if path.is_file():
                print('checked',part,tag,len(rows(part,tag)))
                continue
            jobs=plan(part,tag)
            todo=[(msg,0)for _,_,_,msg,r in jobs if r is None]
            print(utc(),part,tag,len(jobs),'previous',len(jobs)-len(todo),'absent',len(todo))
            if inspect:return
            if todo and llm is None:
                assert physical in (0,1)
                # Physical 0/1 only, mapped by the launcher to CUDA 2/3 on ustc.
                hardware(physical)
                llm=Model(folder/(part+'.sqlite'),physical)
                stack.callback(llm.close)
                llm.model.requires_grad_(False)
            fresh=dict(llm.run(part+' '+tag,todo)) if todo else {}
            result=[]
            for t,i,key,msg,r in jobs:
                z=data(t)
                txt=r['raw'] if r else fresh[key]
                status,q=w.decode(txt)
                result.append(dict(id=str(z['ids'][i]),t=t,i=i,cut=int(z['times'][i]),key=key,
                        status=status,query=q,raw=txt,words=len(q.split()),reused=bool(r)))
            counts=dict(Counter(r['status'] for r in result))
            publish(path,dict(spec=spec(part,tag),rows=result,digest=digest(result),counts=counts,
                   reused=len(jobs)-len(todo),utc=utc(),seconds=monotonic()-started,gpu=llm.device if llm else None))
            rows.cache_clear()
            print(utc(),part,tag,counts)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('part',choices=PARTS)
    cli.add_argument('--physical',type=int,choices=(0,1))
    cli.add_argument('--inspect',action='store_true')
    arg=cli.parse_args()
    generate(arg.part,arg.physical,arg.inspect)
