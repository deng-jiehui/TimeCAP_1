"""Split new prompt keys, never conditions or examples. All arms read the same audited set."""
from value_spanparallel import (ROOT,SEED,SEEDS,TASKS,sha,Path,read,publish,digest,ArgumentParser,
    utc,monotonic,PHASES,spec,prepare,lookup,condition,validate_values,OUT,scores,file,PRIVATE,stamp,
    gather,value_witnessline,patch)
import value_spanparallel

PORTIONS=(0,1)


def split(pending):
    keys=sorted(pending)
    # Hash order is independent of the treatment. A repeated prompt always goes to one worker.
    return tuple({h:pending[h]for h in keys[i::len(PORTIONS)]}for i in PORTIONS)


def join(pending,parts):
    result={}
    for sub in parts:
        assert set(sub).isdisjoint(result)
        result.update(sub)
    validate_values(pending,result)
    return {k:result[k]for k in pending}


def entry(s,i):return ROOT/s/('part'+str(i)+'.json')


def plan(s):
    before,work,ids,pending=prepare(s)
    base=condition(s,before,pending)
    chunks=split(pending)
    assert set(chunks[0]).isdisjoint(chunks[1])and set(chunks[0])|set(chunks[1])==set(pending)
    cfg=dict(inference=base,code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
         hashes=[digest(list(v))for v in chunks])
    return cfg,pending,chunks


def checked(f,cfg,i,chunk):
    x=read(f)
    assert x['spec']==cfg and x['part']==i and x['digest']==digest(x['answers'])
    validate_values(chunk,x['answers'])
    return x


def work(s,i,physical):
    assert i in PORTIONS and not (OUT/'frozen.json').exists()
    if file(s).exists():scores(s);return
    f=entry(s,i);tic=monotonic();cfg,_,groups=plan(s);chunk=groups[i]
    if f.exists():checked(f,cfg,i,chunk);return
    assert not stamp(s).exists()
    folder=PRIVATE/s
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    old=lookup(chunk)
    needed={h:v for h,v in chunk.items()if h not in old}
    print(utc(),s,'part',i,'total',len(chunk),'previous',len(old),'new',len(needed),flush=True)
    if physical is None:return
    assert physical in (0,1)
    # Physical 0/1 -> CUDA_VISIBLE_DEVICES 2/3. Existing engine checks occupancy, RTX 3090 and UUID.
    destination=folder/('part'+str(i)+'.sqlite')
    with patch.multiple(value_witnessline,MODEL_CACHE=destination,LOCK=destination.with_suffix('.lock')):
        done,device,fresh=value_witnessline.inference(needed,physical,s+' part '+str(i))
    rows=join(chunk,(old,done))
    publish(f,dict(spec=cfg,part=i,answers=rows,digest=digest(rows),fresh=fresh,elapsed=monotonic()-tic,
                   utc=utc(),device=device))
    checked(f,cfg,i,chunk)


def finish(s):
    if file(s).exists():scores(s);return
    if stamp(s).exists():gather(s);return
    tic=monotonic();cfg,pending,groups=plan(s)
    records=[checked(entry(s,i),cfg,i,groups[i])for i in PORTIONS]
    merged=join(pending,[v['answers']for v in records])
    receipts=[sha(entry(s,i))for i in PORTIONS]
    publish(stamp(s),dict(spec=cfg['inference'],answers=merged,digest=digest(merged),
           fresh=sum(v['fresh']for v in records),elapsed=sum(v['elapsed']for v in records)+monotonic()-tic,
           seconds_by_part=[v['elapsed']for v in records],utc=utc(),parts=receipts,execution=cfg,
           device=[v['device']for v in records]))
    gather(s)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=PHASES)
    p.add_argument('step',choices=('read','seal'));p.add_argument('--part',type=int,choices=PORTIONS)
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.step=='read':work(a.phase,a.part,a.physical)
    else:finish(a.phase)
