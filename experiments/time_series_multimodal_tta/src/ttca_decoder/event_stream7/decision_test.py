"""Separate label-action changes from actual evidence. Calibration only, no score gate."""
from calibrate import *
from novel import fresh
from search import route
from reader import apply


def direct(t,i,split):
    return dict(regular=(),auto=route(t,i,split),unguided=route(t,i,split,"first"),
            adapt=route(t,i,split,"adapt"),rewrite=route(t,i,split,"adapt",follow="follow"),
            auto_strict=route(t,i,split,"auto",subset="strict"),
            adapt_strict=route(t,i,split,"adapt",subset="strict"))


def decision(st,log):
    assert st.t in qualified() and st.phase=="cal"
    y=labels(st.t,"cal")
    for arm in st.keys:
        for mode in AXES:
            for p_rule in ("balanced","mode"):
                p,pred=st.predict(arm,mode)
                z=st.base
                ref=st.ref
                if p_rule=="mode":
                    ref=z.argmax(-1)
                    pred=p.argmax(-1)
                log.append(line(st.t,arm,p_rule+"_"+mode,y,p,pred,ref))


def run_probe():
    path=CAL/"decision"
    if (path/"complete.json").exists():return
    assert not LOCK.exists() and not SEAL.exists()
    start=monotonic()
    results=[]
    for t in qualified():
        st=Study(t,"dev",[direct,fresh])
        decision(st,results)
    combined=aggregate(results)
    table(path/"per_task.csv",results)
    table(path/"mean.csv",combined)
    publish(path/"complete.json",dict(code=sha(Path(__file__)),tasks=qualified(),training=sha(LOG),
            calibration=sha(path/"mean.csv"),by_task=sha(path/"per_task.csv"),seconds=monotonic()-start,
            review=False,utc=utc()))
    for r in combined:
        if r["mode"]=="mode_conditional":
            print(r["method"],*[round(r[k]*100,2) for k in ("macro_f1","auroc","brier")],r["corrected"],r["damaged"])


if __name__=="__main__":run_probe()
