"""Diagnostic of gap-aware queries with an identical first-hit and two-hit budget."""
from calibrate import *
from novel import rank
from search import query_for,route


def counters(t,i,split):
    q=query_for(t,i,"counter",split)
    result=dict(counter_all=route(t,i,split,"counter"),counter_strict=route(t,i,split,"counter",subset="strict"))
    for mode in ("independent","contrast","experienced"):
        chosen=rank(t,i,q,mode)
        result[mode+"_counter"]=chosen[:2]
        result[mode+"_one_counter"]=chosen[:1]
    return result


if __name__=="__main__":
    from decision_test import decision
    here=CAL/"counter"
    if (here/"complete.json").exists():raise SystemExit()
    assert not LOCK.exists()
    start=monotonic()
    log=[]
    for t in qualified():
        study=Study(t,"dev",[counters])
        decision(study,log)
    summary=aggregate(log)
    table(here/"per_task.csv",log)
    table(here/"mean.csv",summary)
    publish(here/"complete.json",dict(code=sha(Path(__file__)),tasks=qualified(),data=sha(here/"mean.csv"),
                                     review=False,seconds=monotonic()-start,utc=utc()))
    for item in summary:
        if item["mode"].endswith("conditional"):
            print(item["method"],item["mode"],round(item["macro_f1"]*100,2),round(item["auroc"]*100,2))
