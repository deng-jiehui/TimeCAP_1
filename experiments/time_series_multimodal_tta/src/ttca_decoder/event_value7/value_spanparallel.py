"""Read disjoint query keys on a second RTX 3090 while the earlier period is being read."""
from value_spanreader import (ROOT,SEED,SEEDS,TASKS,SPEC,np,sha,Path,read,publish,digest,
     ArgumentParser,utc,monotonic,lru_cache,Counter,defaultdict,book,note,EARLY,TRAIN,CLOSE,PHASES,
     OBSERVED,TASK,batches,spec,jobs,file,scores,validate_values,OUT)
from value_changebank import STASH
from value_witnessline import MODEL_CACHE
from unittest.mock import patch
from contextlib import closing
import sqlite3,json,value_witnessline,value_spanreader

PHASES_=(TRAIN,*PHASES)
PRIVATE=STASH/'predict'
CACHE=PRIVATE/'readings.sqlite'
LOCK=PRIVATE/'exclusive.lock'


def prepare(s):
    before=OBSERVED[:OBSERVED.index(s)]
    work,ids=jobs(s,TASK,batches)
    assert digest(ids)==read(ROOT/s/'plan.json')['design']
    shared=set()
    for old in before:
        # Only request hashes are needed. A still-unfinished earlier job owns its entire plan.
        earlier,keys=jobs(old,TASK,batches)
        assert digest(keys)==read(ROOT/old/'plan.json')['design']
        shared.update(earlier)
    pending={h:q for h,q in work.items()if h not in shared}
    return before,work,ids,pending


def lookup(wanted):
    result={}
    if MODEL_CACHE.is_file():
        with closing(sqlite3.connect(f'file:{MODEL_CACHE}?mode=ro',uri=True,timeout=30))as db:
            for h,v in db.execute('SELECT key,result FROM replies WHERE mode>0'):
                if h in wanted:result[h]=json.loads(v)
    return result


def stamp(s):return ROOT/s/'exclusive.json'


def condition(s,before,pending):
    return dict(spec=spec(s),code=sha(Path(__file__)),plans=[sha(ROOT/r/'plan.json')for r in (*before,s)],
               exclusive=digest(list(pending)))


def infer(s,physical):
    assert not (OUT/'frozen.json').exists()
    start=monotonic();path=stamp(s)
    before,work,ids,pending=prepare(s)
    cfg=condition(s,before,pending)
    if file(s).exists():scores(s);return
    if path.exists():assert read(path)['spec']==cfg;return
    PRIVATE.mkdir(mode=0o700,parents=True,exist_ok=True)
    known=lookup(pending);needed={h:q for h,q in pending.items()if h not in known}
    print(utc(),s,'all',len(work),'earlier',len(work)-len(pending),'already read',len(known),flush=True)
    if physical is None:return
    # The same engine checks occupancy and verifies mapped RTX 3090 UUID (0->2, 1->3) before load.
    with patch.multiple(value_witnessline,MODEL_CACHE=CACHE,LOCK=LOCK):
        done,device,fresh=value_witnessline.inference(needed,physical,s+' exclusive')
    replies=known|done
    validate_values(pending,replies)
    publish(path,dict(spec=cfg,answers=replies,digest=digest(replies),fresh=fresh,
              elapsed=monotonic()-start,utc=utc(),device=device))


def gather(s):
    tic=monotonic()
    if file(s).exists():scores(s);return
    before,work,ids,pending=prepare(s)
    extra=read(stamp(s));replies=extra['answers']
    assert extra['spec']==condition(s,before,pending)and extra['digest']==digest(replies)
    validate_values(pending,replies)
    shared={}
    for old in before:
        previous=scores(old)['answers']
        for h in set(work)&set(previous):
            assert h not in replies and shared.setdefault(h,previous[h])==previous[h]
    answers={h:replies[h]if h in replies else shared[h]for h in work}
    validate_values(work,answers)
    publish(file(s),dict(spec=spec(s),indices=ids,answers=answers,data=digest([ids,answers]),
           seconds=monotonic()-tic+extra['elapsed'],utc=utc(),device=extra['device'],fresh=extra['fresh'],
           saved=len(work)-extra['fresh'],exclusive_file=sha(stamp(s)),
           earlier=[sha(file(v))for v in before]))
    scores(s)
    print(utc(),s,len(work),'complete',len(shared),'reused from earlier phases')


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=PHASES_);p.add_argument('step',choices=('read','seal'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.step=='read':infer(a.phase,a.physical)
    else:gather(a.phase)
