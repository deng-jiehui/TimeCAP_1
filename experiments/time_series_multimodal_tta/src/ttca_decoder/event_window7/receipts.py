"""Small, replayable adapters around two locked producer modules. No new model calls."""
from window_base import *
import facts_plan
from clock_vectors import SUMMARY_QUERY
import sqlite3

# Restore a missing import in the manifest writer. Never change the signed code or its constants.
facts_plan.SUMMARY_QUERY=SUMMARY_QUERY


def finish_quotes():
    sys.path.insert(1,str(WINDOW_CODE.parent/"event_quote7"))
    import citation as q
    rows=q.register()
    if q.RECEIPT.exists():return
    files={}
    missing=set()
    with sqlite3.connect(q.DB.as_uri()+"?mode=ro",uri=True) as db:
        all_answers={key:json.loads(value) for key,value in db.execute("select key,result from replies")}
        count=db.execute("select count(*),sum(tokens),sum(generated),sum(generated>=48) from replies").fetchone()
    assigned=defaultdict(list)
    elapsed=0
    for mode in q.MODES:
        for t in TASKS:
            f=q.DB.parent/(t+"_"+mode+".json")
            saved=read(f)
            assert saved["plan"]==sha(q.PLAN)
            for r,(idx,flag,(s,n)) in zip(saved["rows"],q.jobs(rows,t,mode),strict=True):
                key=q.Model.key(s,n)
                assert r==dict(id=idx,flag=flag,key=key,answer=all_answers[key])
                assigned[key].append((t,idx,flag,mode))
            files[f.name]=sha(f)
            elapsed+=saved["seconds"]
    assert len(assigned)==count[0] and set(assigned)==set(all_answers)
    size=sum(map(len,assigned.values()))
    assert size==len(rows)*len(q.FLAGS)*len(q.MODES)
    publish(q.RECEIPT,dict(plan=sha(q.PLAN),files=files,usage=count,utc=utc(),seconds=elapsed,
            assignments=size,shared=[x for x in assigned.values() if len(x)>1],adapter=sha(Path(__file__)),
            timing="Summed logged inference times. Cache entries counted once per distinct model input."))
    print(size,len(assigned))


if __name__=="__main__":
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument("action",choices=("quotes","seal","simulate","verify"))
    a=p.parse_args()
    if a.action=="quotes":finish_quotes()
    else:
        import fact_scores as fs
        with fs.GUARD.open("a+") as f:
            flock(f,LOCK_EX|LOCK_NB)
            if a.action=="seal":print("sealed",len(fs.freeze()))
            elif a.action=="simulate":fs.simulate()
            else:print("sealed",len(fs.verify()))
