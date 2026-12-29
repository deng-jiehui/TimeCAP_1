"""Two complementary methods for the exact same request. No outcome labels or forecast reruns."""
from evidence_pairs import *
from ask_facts import hardware
from argparse import ArgumentParser
from fcntl import flock,LOCK_EX,LOCK_NB
import sqlite3

DB=RUN_DIR/"results/cache.sqlite"


def jobs(rows,t,mode):
    return [(v["id"],flag,job(v,flag,mode)) for v in rows if v["task"]==t for flag in FLAGS]


def score(physical):
    start=monotonic()
    rows=register()
    if RECEIPT.exists():return
    DB.parent.mkdir(exist_ok=True,parents=True)
    model=None
    files={}
    try:
        for mode in MODES:
            for t in TASKS:
                entries=jobs(rows,t,mode)
                f=DB.parent/(t+"_"+mode+".json")
                if not f.exists():
                    if model is None:
                        hardware(physical)
                        model=Model(DB,physical)
                    before=monotonic()
                    results=model.run(t+" "+mode,[pair for _,_,pair in entries])
                    output=[]
                    for (idx,flag,(prompt,n)),(token,answer) in zip(entries,results,strict=True):
                        assert token==Model.key(prompt,n)
                        output.append(dict(id=idx,flag=flag,key=token,answer=answer))
                    publish(f,dict(utc=utc(),plan=sha(PLAN),device=model.device,rows=output,seconds=monotonic()-before))
                saved=read(f)
                assert saved["plan"]==sha(PLAN)
                for record,(idx,flag,(prompt,n)) in zip(saved["rows"],entries,strict=True):
                    assert record["key"]==Model.key(prompt,n) and record["id"]==idx and record["flag"]==flag
                files[f.name]=sha(f)
                print(utc(),"done",t,mode,len(entries),flush=True)
    finally:
        if model is not None:model.close()
    with sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True) as db:
        count=db.execute("SELECT count(*),sum(tokens),sum(generated),sum(generated>=48) FROM replies").fetchone()
    assert count[0]==len(rows)*len(FLAGS)*len(MODES)
    publish(RECEIPT,dict(plan=sha(PLAN),files=files,usage=count,utc=utc(),seconds=monotonic()-start))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--physical",type=int,choices=(0,1),required=True)
    a=p.parse_args()
    assert PLAN.exists()
    with (RUN_DIR/"writer.lock").open("a+") as h:
        flock(h,LOCK_EX|LOCK_NB)
        score(a.physical)
