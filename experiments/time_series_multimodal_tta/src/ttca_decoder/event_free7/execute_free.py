"""Second, unconstrained search and one shared 9B judgment for each (origin,document,visibility)."""
from pathlib import Path
from collections import Counter
from time import monotonic
from fcntl import flock,LOCK_NB,LOCK_EX
import numpy as np
from free_config import LOCK,OUT,TASKS,INDEX,sha,digest,read,publish,utc
from opening import parse,DIR
from inference import Model
from observations import Hidden
from archive_search import catalog,prepare,follow_prompt,routes,reading,ARMS
from vector_full import DONE as VECTORS,encode

STAGE=OUT/"search"
READY=STAGE/"complete.json"


def parents():
    return dict(index=sha(INDEX),config=sha(LOCK),semantic=sha(VECTORS))


def check_task(t):
    path=STAGE/(t+".json")
    note=read(path)
    assert note["parents"]==parents() and note["task"]==t
    assert note["n"]==len(note["rows"])==len(set(r["id"] for r in note["rows"]))
    return note


def verify():
    a=read(READY)
    assert a["parents"]==parents() and a["n"]==757
    for t in TASKS:
        assert a["files"][t]==sha(STAGE/(t+".json"))
        check_task(t)
    return a


def continuation(t,rows,cat,model):
    out=[{} for _ in rows]
    for which in ("agent","blind"):
        requests=[]
        kept=[]
        for i,r in enumerate(rows):
            p=follow_prompt(t,r,cat,which=="blind")
            if p is None:
                out[i][which]=dict(status="no_candidate",raw="",query="",cache=None)
            else:
                requests.append((p,0))
                kept.append(i)
        answers=model.run(t+" follow "+which,requests)
        for i,(key,raw) in zip(kept,answers,strict=True):
            status,query=parse(raw,True)
            out[i][which]=dict(status=status,raw=raw,query=query,cache=key)
        print(utc(),t,which,dict(Counter(x[which]["status"] for x in out)),flush=True)
    return out


def requests_for(t,rows,cat,replies):
    traces=[]
    prompts=[]
    for i,(r,extra) in enumerate(zip(rows,replies,strict=True)):
        arms=routes(t,r,cat,extra)
        items={}
        for arm,indices in arms.items():
            kind="headline" if arm=="headlines" else "full"
            for j in indices:
                key=f"{kind}:{j}"
                if j<0 or key in items:
                    continue
                prompt,meta=reading(t,r,j,cat,kind)
                items[key]=dict(meta,slot=len(prompts))
                prompts.append(prompt)
        traces.append(dict(id=r["id"],phase=r["phase"],support=r["support"],query=r["query"],
                         first_parse=r["status"],follow=extra,arms=arms,readings=items))
    return traces,prompts


def run_task(t,cat,model,reader):
    now=monotonic()
    rows=prepare(t,cat)
    replies=continuation(t,rows,cat,model)
    traces,prompts=requests_for(t,rows,cat,replies)
    read_start=monotonic()
    print(utc(),t,"reader",len(prompts),flush=True)
    _,logits,counts=reader.encode(t+" read",prompts,False)
    assert logits.shape==(len(prompts),4) and np.isfinite(logits).all()
    for r in traces:
        for key,data in r["readings"].items():
            data["logits"]=logits[data["slot"]].tolist()
    sig=publish(STAGE/(t+".json"),dict(parents=parents(),task=t,rows=traces,n=len(traces),
                 device=model.device,reader=counts,utc=utc(),seconds=monotonic()-now,
                 read_seconds=monotonic()-read_start))
    print(utc(),t,"sealed",len(traces),counts,"elapsed",round(monotonic()-now,1),flush=True)
    return sig


def partition():
    # Balance by counts alone. A task never crosses devices and neither do its treatment arms.
    counts={t:len(read(DIR/(t+".json"))["rows"]) for t in TASKS}
    groups=[[],[]]
    for t in sorted(TASKS,key=lambda t:-counts[t]):
        g=min(groups,key=lambda x:sum(counts[k] for k in x))
        g.append(t)
    assert not set(groups[0])&set(groups[1]) and set(groups[0]+groups[1])==set(TASKS)
    return groups


def complete():
    with (STAGE/".join").open("a") as f:
        flock(f,LOCK_EX)
        if READY.exists():
            return verify()
        if not all((STAGE/(t+".json")).exists() for t in TASKS):
            return
        notes={t:check_task(t) for t in TASKS}
        n=sum(d["n"] for d in notes.values())
        assert n==757
        files={t:sha(STAGE/(t+".json")) for t in TASKS}
        publish(READY,dict(parents=parents(),n=n,files=files,partitions=partition(),
                 summed_task_seconds=sum(q["seconds"] for q in notes.values()),utc=utc()))
        verify()


def run(action,physical,part=None):
    if action=="encode":
        return encode(physical)
    from check_free import verify_lock
    verify_lock()
    if READY.exists():
        return verify()
    cat=catalog()
    STAGE.mkdir(exist_ok=True)
    model=None
    try:
        n=0
        for i,tasks in enumerate(partition()):
            if part is not None and part!=i:
                continue
            with (STAGE/f".part{i}").open("a") as f:
                flock(f,LOCK_EX|LOCK_NB)
                for t in tasks:
                    path=STAGE/(t+".json")
                    if not path.exists():
                        if model is None:
                            model=Model(STAGE/f"follow{i}.sqlite",physical)
                            reader=Hidden(model,STAGE/"logits")
                        run_task(t,cat,model,reader)
                    n+=check_task(t)["n"]
                    print(utc(),"part",i,"total completed by process",n,flush=True)
            if model is not None:
                model.close()
                model=None
    finally:
        if model is not None:
            model.close()
    complete()
