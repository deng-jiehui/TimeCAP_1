"""Generate a new proposal with the updated 9B, under the original unconstrained writing instruction."""
from value_data import OUT,CACHE,SEED,SEEDS,TASKS,sha,read,publish,utc,Path,digest,ArgumentParser,monotonic,Counter
from value_examples import examples
from value_writer import w,spec,TAGS
from value_lessons import ADAPT,schedule_path,MODES
from value_agent import actions,decisions
from replay_data import Model,hardware,ready,flock,LOCK_EX,LOCK_NB
from unittest.mock import patch
from contextlib import ExitStack

DEST=OUT/'new_words'
STATE=CACHE/'new_words'


def folder(stage,mode):
    assert stage in ('cal','review') and mode in MODES
    return DEST/mode/stage


def file(stage,mode,seed):
    return folder(stage,mode)/(str(seed)+'.json')


def contract(stage,mode,seed):
    return dict(code=sha(Path(__file__)),mode=mode,training_seed=seed,proposal=spec(stage,TAGS[0]),
                updates=sha(schedule_path(stage)),actions=sha(decisions(stage,mode,seed)))


def commands(stage,mode,seed,bank,order):
    by_id=actions(stage,mode,seed)
    checkpoints=read(decisions(stage,mode,seed))['spec']['checkpoints']
    for k,checksum in enumerate(checkpoints):
        ids=[r for r in order if by_id[r['id']]['update']==k]
        jobs=[(bank[r['keys'][0]][0],0)for r in ids]
        yield k,checksum,ids,jobs


def sample(llm,stage,mode,seed,bank,order):
    from value_adapter import weight,load_adapter,query_lora
    dest=file(stage,mode,seed)
    info=contract(stage,mode,seed)
    if ready(dest,info):return
    start=monotonic()
    result={}
    for k,checksum,ids,jobs in commands(stage,mode,seed,bank,order):
        path=weight(stage,mode,seed,k)
        assert sha(path)==checksum and read(path.with_suffix('.json'))['weights']==checksum
        checkpoint=load_adapter(llm.model,path).eval()
        def key(q,n):return digest([checksum,Model.key(q,n)])
        with patch.object(llm,'key',key),query_lora.intercept(llm.model,checkpoint):
            responses=llm.run('%s %s %i round %i'%(stage,mode,seed,k),jobs)
        for r,(token,raw),job in zip(ids,responses,jobs,strict=True):
            assert token==key(*job)
            status,q=w.decode(raw)
            result[r['id']]=dict(id=r['id'],t=r['t'],cut=r['cut'],key=token,raw=raw,
                      status=status,query=q,checkpoint=k,changed=raw!=bank[r['keys'][0]][1])
    rows=[result[r['id']]for r in order]
    status=dict(Counter(r['status']for r in rows))
    changed=sum(r['changed']for r in rows)
    publish(dest,dict(spec=info,rows=rows,digest=digest(rows),status=status,changed=changed,
                      seconds=monotonic()-start,utc=utc(),gpu=llm.device))
    print(utc(),stage,mode,seed,'changed from frozen',changed,status)


def generate(stage,mode,seeds,physical):
    STATE.mkdir(exist_ok=True,parents=True)
    assert not (OUT/'frozen.json').exists()
    with ExitStack()as stack:
        f=stack.enter_context((STATE/(stage+'_'+mode+'.lock')).open('a+'))
        flock(f,LOCK_NB|LOCK_EX)
        pending=[s for s in seeds if not ready(file(stage,mode,s),contract(stage,mode,s))]
        if not pending:return
        bank,order=examples(stage)
        # Physical 0,1 map to logical 2,3 on ustc and hardware() checks the visible UUID.
        hardware(physical)
        llm=Model(STATE/(stage+'_'+mode+'.sqlite'),physical)
        stack.callback(llm.close)
        llm.model.requires_grad_(False)
        for seed in pending:
            sample(llm,stage,mode,seed,bank,order)


def requests(stage,mode):
    groups=[]
    for seed in SEEDS:
        record=read(file(stage,mode,seed))
        assert record['spec']==contract(stage,mode,seed) and digest(record['rows'])==record['digest']
        groups.append(record['rows'])
    for rows in zip(*groups,strict=True):
        assert len(set(r['id']for r in rows))==1
        yield rows[0]['id'],{str(s):(r['status'],r['query'])for s,r in zip(SEEDS,rows,strict=True)}


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    p.add_argument('mode',choices=MODES)
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS))
    p.add_argument('--physical',type=int,choices=(0,1),required=True)
    v=p.parse_args()
    generate(v.stage,v.mode,v.seeds,v.physical)
