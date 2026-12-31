"""Cache final MLP inputs for proposals and the explicit STOP answer, never their outcomes."""
from value_data import (OUT,PARTS,TASKS,read,sha,Path,digest,publish,monotonic,utc,ArgumentParser,old)
from value_examples import examples,earlier,DIR,HIDDEN
from replay_data import (Model,hardware,flock,LOCK_EX,LOCK_NB,ready,REVISION,SYSTEM,LIMIT,SEED)
from query_lora import torch,write_tensor,capture,representation
import query_lora
from contextlib import ExitStack
from functools import lru_cache

FEATURES=DIR/'features'


def note(stage):return FEATURES/(stage+'.json')


def spec(stage):
    return dict(prompts=sha(DIR/'verified'/(stage+'.json')),model=REVISION,system=digest(SYSTEM),
        layer=sha(Path(query_lora.__file__)),limit=LIMIT,seed=SEED,stage=stage,source=sha(Path(__file__)))


def read_block(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def features(stage):
    assert ready(note(stage),spec(stage))
    info=read(note(stage))
    jobs,_=examples(stage)
    current={}
    for rel,checksum in info['blocks'].items():
        p=HIDDEN/stage/rel
        assert sha(p)==checksum
        current.update(read_block(p))
    inherited=earlier()
    for p in set(inherited[h]for h in jobs if h in inherited):
        items=read_block(p)
        for h,item in items.items():
            if h in jobs and inherited[h]==p:
                assert h not in current
                current[h]=item
    assert set(current)==set(jobs)
    return {h:current[h]for h in jobs}


def collect(stage,physical):
    start=monotonic()
    plan=spec(stage)
    if ready(note(stage),plan):return
    assert not (OUT/'frozen.json').exists()
    keys=earlier()
    jobs,_=examples(stage)
    todo=sorted((h for h in jobs if h not in keys),key=lambda k:(len(jobs[k][0]),k))
    print(utc(),stage,'proposal representations',len(jobs),'inherited',len(jobs)-len(todo),'new',len(todo))
    path=HIDDEN/stage
    path.mkdir(parents=True,exist_ok=True)
    blocks={}
    with ExitStack() as stack:
        lock=stack.enter_context((path/'progress.lock').open('a+'))
        flock(lock,LOCK_EX|LOCK_NB)
        llm=None
        for j in range(0,len(todo),4):
            chosen=todo[j:j+4]
            p=path/(digest([REVISION,plan['layer'],chosen])+'.pt')
            if not p.exists():
                if llm is None:
                    # ustc mapping physical 0/1 -> CUDA 2/3. Verify name, UUID, occupancy before use.
                    hardware(physical)
                    llm=Model(path/'model.sqlite',physical)
                    stack.callback(llm.close)
                    llm.model.requires_grad_(False)
                sample=capture(llm,[jobs[h]for h in chosen])
                write_tensor(p,dict(zip(chosen,sample,strict=True)))
            blocks[p.name]=sha(p)
            stored=read_block(p)
            assert list(stored)==chosen
            for h,item in stored.items():
                if llm is not None:assert representation(llm,*jobs[h])[1]==item['y'].tolist()
                for key in ('x','u'):
                    assert len(item[key])==len(item['y']) and torch.isfinite(item[key]).all()
            if j%128==0 or j+4>=len(todo):print(utc(),stage,j+len(chosen),'/',len(todo))
        publish(note(stage),dict(spec=plan,blocks=blocks,n=len(jobs),new=len(todo),
                inherited=len(jobs)-len(todo),utc=utc(),gpu=llm.device if llm else None,seconds=monotonic()-start))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PARTS)
    p.add_argument('--physical',type=int,choices=(0,1),required=True)
    opt=p.parse_args()
    collect(opt.stage,opt.physical)
