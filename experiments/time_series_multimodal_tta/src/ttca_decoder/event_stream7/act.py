"""Cached and resumable 9B actions. ustc: physical 0 and 1 map to indices 2 and 3."""
from stream_config import *
from ask import QUERY,ask
from argparse import ArgumentParser
from inputs import REVISION,LIMIT
from inference import Model,hardware
from events import SYSTEM
from opening import parse
import random,importlib


def target(name,split,t):
    return QUERY/name/split/(t+".json")


def plan(name,split,t):
    if split=="review":
        assert LOCK.exists() and not SCORE.exists()
    if name=="first":
        records=ask(t,split)
    else:
        assert name.isidentifier()
        records=importlib.import_module("action_"+name).actions(t,split)
    assert len(set(x["id"] for x in records))==len(records)
    return records


def provenance(name,split,records):
    code=HERE/("ask.py" if name=="first" else "action_"+name+".py")
    return dict(name=name,split=split,code=sha(code),runner=sha(Path(__file__)),base=sha(SCREEN),
           lock=sha(LOCK) if split=="review" else None,prompts=digest(records),
           model=REVISION,seed=SEED,temperature=0,top_p=1,max_new_tokens=LIMIT,system=digest(SYSTEM))


def cached(name,split,t,requests=None):
    if requests is None:requests=plan(name,split,t)
    f=target(name,split,t)
    out=read(f)
    assert out["config"]==provenance(name,split,requests)
    for a,b in zip(out["rows"],requests,strict=True):
        assert a["id"]==b["id"] and a["cache"]==Model.key(b["prompt"],b.get("mode",0))
    return out["rows"]


def execute(name,split,tasks,physical):
    np.random.seed(SEED)
    random.seed(SEED)
    assert read(SCREEN)["roles"]
    model=None
    try:
        for t in tasks:
            f=target(name,split,t)
            requests=plan(name,split,t)
            if not f.exists():
                f.parent.mkdir(parents=True,exist_ok=True)
                start=monotonic()
                assert len(set(r.get("mode",0) for r in requests))<=1
                if requests and model is None:
                    hardware(physical)
                    model=Model(QUERY/name/f"{split}_p{physical}.sqlite",physical)
                result=model.run(t+" "+name,[(r["prompt"],r.get("mode",0)) for r in requests]) if requests else []
                records=[]
                for r,(k,raw) in zip(requests,result,strict=True):
                    status,q=parse(raw,allow_stop=True) if not r.get("mode") else ("scores","")
                    meta={key:v for key,v in r.items() if key!="prompt"}
                    records.append(dict(**meta,cache=k,raw=raw,status=status,query=q))
                publish(f,dict(config=provenance(name,split,requests),rows=records,
                      n=len(records),seconds=monotonic()-start,utc=utc(),device=model.device if requests else None))
            output=cached(name,split,t,requests)
            print(utc(),t,len(output),"distinct",len(set(x["query"] for x in output)),
                  "invalid",sum(x["status"]=="invalid" for x in output),flush=True)
    finally:
        if model is not None:model.close()


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("action")
    cli.add_argument("split",choices=("dev","review"))
    cli.add_argument("--tasks",nargs="+",choices=TASKS,default=TASKS)
    cli.add_argument("--physical",type=int,required=True,choices=(0,1))
    args=cli.parse_args()
    execute(args.action,args.split,args.tasks,args.physical)
