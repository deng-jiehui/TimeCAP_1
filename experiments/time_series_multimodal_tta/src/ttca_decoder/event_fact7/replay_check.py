"""Independent audit of the signed 375 forecasts. Read stored outputs only, no labels, no model calls."""
import sys,csv,sqlite3,hashlib
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parent.parent/"event_release7"))
from grade_release import validate,verify_bank,D,ARMS,TASKS,RUN,read,table,publish,sha,utc,SUMMARY
from opportunity import training,predecessor,neighborhood,policy_margin,pair_margin,options,page
from records import PLACES,valid
from frame import state,late
from release_index import pool,activate
import numpy as np
from time import monotonic
from collections import Counter

AUDIT=RUN/"inspection"
STAMP=AUDIT/"complete.json"
ROUTES=("regular","auto","automatic","agent","before","after","selective","automatic_pair")


def checked_rows(name):
    with (D/(name+".csv")).open() as file:return list(csv.DictReader(file))


def required(t,idx,book,choices):
    # No access to the current proposed search, its answer, scores, or material contents.
    past=list(predecessor(t,idx,book))
    w=neighborhood(-np.array([s for s,_ in past]))
    hist=[(p,r) for p,(_,r) in zip(w,past,strict=True)]
    assert all(r["end"]<int(state(t)["times"][idx]) for _,r in hist)
    limit=policy_margin(hist,"agent","experienced")
    return len(choices)>1 and limit>0,limit,hist


def profile(t,data,logs,token_map,out):
    book=training(t)
    case=state(t)
    def arm(name):return ARMS.index(name)
    auto,free,switch,first=map(arm,("automatic","agent","selective","before"))
    cache=read(RUN/"requests/later/dev"/(t+".json"))["rows"]
    n=len(data["ids"])
    assert len(cache)==n
    for j,(item,pos) in enumerate(zip(cache,late(t),strict=True)):
        idx=int(pos)
        key=str(data["ids"][j])
        row=logs[t,key]
        assert item["id"]==key==case["ids"][idx] and item["i"]==idx
        cut,end=map(int,(case["times"][idx],case["end"][idx]))
        assert cut==data["times"][j] and cut<end
        choices={d["uid"]:d for d in options(t,idx)}
        assert all(valid(d,PLACES[t],cut,end) for d in choices.values())
        assert all(hashlib.sha256(d["body"].encode()).hexdigest()==d["content"] for d in choices.values())
        doc=data["docs"][:,j]
        assert set(doc)<=set(choices)|{""}
        called,risk,past=required(t,idx,book,tuple(choices))
        assert bool(called)==(row["ask"]=="True") and abs(risk-float(row["prior"]))<1.e-12
        active=auto
        if called:
            assert item["status"]=="search"
            diff,count=pair_margin(past,(doc[free],item["query"]),(doc[auto],""))
            assert abs(diff-float(row["margin"]))<1.e-12 and count==int(row["paired_history"])
            if diff>0:active=free
        assert (active==free)==(row["replace"]=="True")
        for k,expected in [(switch,active),(first,free if called and doc[free] else auto)]:
            assert doc[k]==doc[expected]
            for a in ("p","pred"):
                np.testing.assert_array_equal(data[a][k,:,j],data[a][expected,:,j])
        assert (data["p"][arm("regular"),:,j]==data["p"][arm("selective_no_payload"),:,j]).all()
        # Costs are measured only after replay. No claim of elapsed-time savings.
        prompt,generation=token_map[item["cache"]]
        front=dict(task=t,id=key,day=row["date"],options=len(choices),called=int(called),
            distinct=int(doc[free]!=doc[auto]),used=int(active==free),prompt=prompt,output=generation)
        out["cost"].append(front)
        for name in ROUTES:
            k=arm(name)
            source=choices[doc[k]] if doc[k] else None
            out["traces"].append(dict(task=t,id=key,arm=name,source=source["source"] if source else "none",
                kind=source["kind"] if source else "none",uid=doc[k],mode=data["mode"][k,j],
                age_hours=(cut-source["ts"])/3600 if source else "",
                valid_window=int(bool(source and source["begin"] is not None and source["until"] is not None)),
                p_shift=float(np.abs(data["p"][k,:,j]-data["p"][auto,:,j]).sum(-1).mean()/2),
                new_doc=int(doc[k]!=doc[auto]),different_vote=int(row["vote_"+name]!=row["vote_automatic"]),
                changed_from_regular=int(row["vote_"+name]!=row["vote_regular"])))
        if row["vote_selective"]!=row["vote_automatic"]:
            out["decisions"].append(dict(**front,query=item["query"],automatic=choices[doc[auto]]["source"],
                proposal=choices[doc[free]]["source"],baseline=row["vote_regular"],default=row["vote_automatic"],
                final=row["vote_selective"],prior=risk,margin=diff,pairs=count))


def audit():
    start=monotonic()
    validate()
    if STAMP.exists():
        m=read(STAMP)
        assert m["code"]==sha(Path(__file__)) and m["source"]==sha(SUMMARY)
        assert all(sha(AUDIT/file)==value for file,value in m["files"].items())
        return m
    bank=verify_bank()
    activate()
    pool()
    logs={(r["task"],r["id"]):r for r in checked_rows("matched")}
    assert len(logs)==375
    db=RUN/"requests/later/dev_p0.sqlite"
    with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as conn:
        tokens={k:(a,b) for k,a,b in conn.execute("SELECT key,tokens,generated FROM replies")}
    out={name:[] for name in ("cost","traces","decisions")}
    for t in TASKS:profile(t,bank[t],logs,tokens,out)
    costs=out["cost"]
    assert len(costs)==len(tokens)==len(logs)
    def sums(rows):return {k:sum(v[k] for v in rows) for k in ("called","distinct","used","prompt","output")}
    paths={k+".csv":table(AUDIT/(k+".csv"),v) for k,v in out.items()}
    check=dict(code=sha(Path(__file__)),source=sha(SUMMARY),files=paths,utc=utc(),seconds=monotonic()-start,
        n=len(costs),checkpoints=len(ARMS),query_caps=sum(v["output"]>=48 for v in costs),
        total=sums(costs),conditional=sums([v for v in costs if v["called"]]),
        verified_reads=len(checked_rows("reads")),changed=len(out["decisions"]),opened_answers=False)
    publish(STAMP,check)
    return check


if __name__=="__main__":print(audit())
