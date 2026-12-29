"""Identify an incremental signal by removing the same reader's no-document logits."""
from proof_tests import response,condition,STRENGTH,LOSS_CAP,PREFLIGHT
from claim_extras import all_data
from lookup import *
from stream_base import labels
from local_history import neighbors_by_id
from check_base import vote

DIRECT=("auto","strong","paired","merged","ordinary_core","original","front",
        "free","ground","ground_core","valid_ground","clock","clock_core","valid")
PROOFS={"free_proof":("free","initial"),"ground_proof":("ground","responds"),
        "time_proof":("clock","timed"),"aligned_ground":("valid_ground","responds"),
        "agent":("valid","timed"),"agent_core":("clock_core","timed"),"verified":("valid","timed"),
        "same_auto":("auto","timed"),"same_strong":("strong","timed"),
        "same_paired":("paired","timed"),"same_free":("free","timed")}
# Primary route and all rivals use the identical factual score. Title and blank hold the read decision fixed.
STRIP={"agent_title":("agent","title"),"agent_blank":("agent","blank"),
       "clock_title":("clock","title"),"strong_title":("strong","title")}
COMMON=("regular",*DIRECT,*PROOFS,*STRIP)
LEARN={"adaptive":("regular","free_proof","agent"),
       "machine":("regular","auto","strong"),
       "with_agent":("regular","strong","agent")}
BALANCE=("regular","auto","strong","clock","agent","adaptive","machine")
ARMS=(*COMMON,*LEARN,*(name+"_balanced" for name in BALANCE))
assert len(ARMS)==len(set(ARMS))


def impossible(query):
    # A measurement with a future reference is impossible. This is deliberately conservative:
    # dated announcements and outlooks can legitimately refer to future periods.
    actual=re.search(r"\b(observed|recorded|measured|realized|observations?)\b",query,re.I)
    ahead=re.search(r"\b(next|tomorrow|upcoming|future|forecast (window|period|horizon))\b",query,re.I)
    planned=re.search(r"\b(forecast|scheduled|expected|announced|outlook|prediction|projection)\b",
                      re.sub(r"forecast (window|period|horizon)","",query,flags=re.I),re.I)
    return bool(actual and ahead and not planned)


def readout(p,scores,i,uid,verdict,mode):
    if not uid or mode=="blank" or verdict!="accepted":return p
    reference=scores[i,"read",""]
    actual=scores[i,mode,uid]
    assert np.all(reference>0) and np.all(actual>0)
    shift=np.log(actual)-np.log(reference)
    return response(p,shift,verdict)


def scored(t,phase,i):
    z=view(t)
    prior=z["p"][:,i]
    offers=clocked(t,phase,i)
    data=all_data(t,phase)
    result={"regular":dict(uid="",verdict="none",p=prior,mode="fixed")}
    queries={"initial":first(t,i,phase),"responds":phrase(t,phase,i),"timed":phrase_at(t,phase,i)}
    def record(name,uid,verdict,mode):
        p=readout(prior,data,i,uid,verdict,mode)
        if verdict!="accepted" or mode=="blank":np.testing.assert_array_equal(prior,p)
        assert (p>0).all() and np.isfinite(p).all()
        assert np.ptp(np.log(p/prior),axis=1).max()<=LOSS_CAP+1.e-9
        result[name]=dict(uid=uid,verdict=verdict,mode=mode,p=p)
    for name in DIRECT:
        key=offers[name]
        record(name,key,"accepted" if key else "empty","read")
    for name,(route,kind) in PROOFS.items():
        uid=offers[route]
        q=queries[kind]
        if not q:uid=""
        if kind=="timed" and name!="verified" and impossible(q):
            uid,verdict="","impossible"
        elif not uid:verdict="empty"
        else:
            # Unfiltered proof arms isolate the direct answer check. The other arms require timing as well.
            explicit=name not in ("time_proof","free_proof","ground_proof")
            verdict=condition(t,i,uid,data[i,kind,uid],q if explicit else "")
        record(name,uid,verdict,"read")
    for name,(base,mode) in STRIP.items():
        trace=result[base]
        record(name,trace["uid"],trace["verdict"],mode)
    np.testing.assert_array_equal(result["agent_blank"]["p"],prior)
    assert list(result)==list(COMMON)
    return result


PRACTICE=FACTS/"practice"


def train(t):
    """Feedback is based exclusively on earlier, resolved training examples, never calibration."""
    assert not FORECAST.exists()
    start=monotonic()
    path=PRACTICE/(t+".json")
    if path.exists():
        credits(t)
        return
    y=labels(t,"fit")
    z=view(t)
    n0=min(points(t,"cal"))
    rows=[]
    for i in points(t,"practice"):
        assert z["end"][i]<z["times"][n0]
        truth=np.eye(len(SPEC[t]["classes"]))[y[i]]
        active=scored(t,"practice",i)
        def loss(x):return float(np.mean(((x["p"]-truth)**2).sum(-1))/2)
        prior=loss(active["regular"])
        feedback={k:dict(gain=prior-loss(o),uid=o["uid"],verdict=o["verdict"]) for k,o in active.items()}
        rows.append(dict(i=i,id=str(z["ids"][i]),end=int(z["end"][i]),feedback=feedback))
    publish(path,dict(code=sha(Path(__file__)),plan=sha(MANIFEST),n=len(y),utc=utc(),
                 samples=rows,seconds=monotonic()-start))


@lru_cache(maxsize=None)
def credits(t):
    data=read(PRACTICE/(t+".json"))
    assert data["code"]==sha(Path(__file__)) and data["plan"]==sha(MANIFEST)
    assert [x["i"] for x in data["samples"]]==points(t,"practice")
    return {x["i"]:x for x in data["samples"]}


def choice(t,i):
    known=credits(t)
    nearby=neighbors_by_id(t,i)
    rows=[(dist,known[r["i"]]) for dist,r in nearby if r["i"] in known]
    assert all(r["end"]<view(t)["times"][i] for _,r in rows)
    assert len(rows)==len(known)
    w=neighborhood(np.array([dist for dist,_ in rows]))
    # Same order as the previous empirical reference, no thresholds or learned blend.
    value={k:sum(s*r["feedback"][k]["gain"] for s,(_,r) in zip(w,rows,strict=True))
           for k in COMMON}
    return {method:max(arms,key=value.get) for method,arms in LEARN.items()}


def predictions(t):
    z=view(t)
    ids=points(t,"cal")
    n=len(ids)
    k=len(SPEC[t]["classes"])
    p=np.empty((len(ARMS),len(SEEDS),n,k))
    docs=np.full((len(ARMS),n),"",dtype="U28")
    verdicts=np.full_like(docs,"")
    names=np.full_like(docs,"")
    for j,i in enumerate(ids):
        picked=choice(t,i)
        candidates=scored(t,"cal",i)
        for a,arm in enumerate(ARMS):
            route=arm.removesuffix("_balanced")
            name=picked.get(route,route)
            trace=candidates[name]
            p[a,:,j]=trace["p"]
            docs[a,j]=trace["uid"]
            verdicts[a,j]=trace["verdict"]
            names[a,j]=name
    pred=p.argmax(axis=-1)
    off,slope=z["off"][:,ids],z["slope"][:,ids]
    for name in BALANCE:
        a=ARMS.index(name+"_balanced")
        pred[a]=(off+slope*p[a]).argmax(-1)
    np.testing.assert_array_equal(pred[ARMS.index("regular_balanced")],z["pred"][:,ids])
    np.testing.assert_array_equal(p[0],z["p"][:,ids])
    np.testing.assert_allclose(p.sum(-1),1.,atol=1.e-9)
    return dict(ids=z["ids"][ids],dates=z["dates"][ids],times=z["times"][ids],
       p=p,pred=pred,docs=docs,verdict=verdicts,route=names,arms=ARMS,seeds=SEEDS)
