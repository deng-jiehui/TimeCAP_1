"""Negative controls over real dated records. No labels, weights, or generated decisions."""
from lookup import *
from reader import apply
from replay import LOSS_CAP
from release_effect import STRENGTH
from screen import validate as check_base
from records import valid
from copy import deepcopy

PREFLIGHT=FACTS/"safety/complete.json"


def condition(t,i,uid,posterior,query):
    z=view(t)
    if not uid:return "empty"
    if not valid(doc(uid),PLACES[t],int(z["times"][i]),int(z["end"][i])):return "inadmissible"
    if wants_interval(query) and not overlap(t,i,uid):return "no_overlap"
    status=int(np.argmax(posterior))
    return ("accepted","unsupported","outside")[status]


def response(p,shift,answer):
    if answer!="accepted":return p
    return apply(p,shift,STRENGTH,LOSS_CAP)


def trial(t,i,k):
    d=doc(k)
    z=view(t)
    a,b=int(z["times"][i]),int(z["end"][i])
    loc=PLACES[t]
    assert documented(d,a,b,loc)
    assert not documented(d,d["until"],d["until"]+DAY,loc)
    assert not documented(d,d["begin"]-DAY,d["begin"],loc)
    assert not documented(dict(d,ts=a+1),a,b,loc)
    if d["scope"]:assert not documented(d,a,b,"other area")
    p=z["p"][:,i]
    intervention=np.array([np.linspace(-2,2,p.shape[-1])]*len(p))
    q="latest reported forecast revision"
    for test in ("unsupported","outside","empty","no_overlap","inadmissible"):
        np.testing.assert_array_equal(response(p,intervention,test),p)
    assert condition(t,i,k,[.7,.2,.1],q)=="accepted"
    assert condition(t,i,k,[.3,.6,.1],q)=="unsupported"
    assert condition(t,i,k,[.1,.2,.7],q)=="outside"
    adjusted=response(p,intervention,"accepted")
    assert (adjusted!=p).any() and np.ptp(np.log(adjusted/p),axis=1).max()<=LOSS_CAP+1.e-10
    return int(bool(d["scope"]))


def exercise():
    check_base()
    assert wants_interval("Was an updated forecast published?")
    assert not wants_interval("Was an observation reported?")
    before=monotonic()
    output=[]
    for t in TASKS:
        for phase in STAGES:
            n=other=unknown=0
            for i in points(t,phase):
                for uid in listing(t,i):
                    if overlap(t,i,uid):
                        n+=1
                        other+=trial(t,i,uid)
                    else:
                        assert condition(t,i,uid,[1.,0.,0.],"revised forecast")=="no_overlap"
                        unknown+=1
            output.append(dict(task=t,phase=phase,dated=n,bad_location=other,
                   past_window=n,future_window=n,late=n,missing_interval=unknown))
    totals=Counter()
    for row in output:totals.update({k:v for k,v in row.items()if k not in ("phase","task")})
    f=PREFLIGHT.parent/"checks.csv"
    if not PREFLIGHT.exists():
        publish(PREFLIGHT,dict(inputs=sha(MANUAL),code=sha(Path(__file__)),checks=table(f,output),
           totals=dict(totals),utc=utc(),seconds=monotonic()-before,uses_outcomes=False))
    info=read(PREFLIGHT)
    assert info["inputs"]==sha(MANUAL) and info["code"]==sha(Path(__file__)) and info["checks"]==sha(f)
    assert info["totals"]==totals
    print(info["totals"])


if __name__=="__main__":exercise()
