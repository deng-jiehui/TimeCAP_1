"""Construct all proposed forecasts before accessing the separate early calibration outcome slice."""
from window_model import *
from evidence_response import readout
from proof_tests import LOSS_CAP,STRENGTH
from check_base import vote
from stream_base import labels
from records import valid
import receipts,facts_plan as parent

LEARNED={"auto_credit":"new_auto","given_credit":"given_auto","strong_credit":"new_strong",
         "agent_credit":"clock_dynamic","proof_credit":"agent_dynamic"}
CONTEST={"two_auto":("new_strong","new_auto"),"auto_and_agent":("new_strong","clock_dynamic")}
RETAIN=("regular","new_auto","new_strong","clock_dynamic","agent_dynamic","given_auto","agent_credit","auto_credit")
ALL=(*BASE,*DIRECT,*CHECKED,*HIDDEN,*LEARNED,*CONTEST,*(k+"_balanced" for k in RETAIN))
assert len(ALL)==len(set(ALL))
TRACK=RESULTS/"practice"
KEYS=(("agent_dynamic","regular"),("agent_dynamic","new_auto"),("agent_dynamic","new_strong"),
      ("agent_dynamic","check_auto"),("agent_dynamic","check_strong"),("agent_dynamic","proof_default"),
      ("clock_dynamic","new_auto"),("clock_dynamic","given_auto"),("clock_dynamic","clock_default"),
      ("auto_and_agent","two_auto"))
PAIRS=KEYS+(
      ("clock_dynamic","regular"),("clock_dynamic","clock"),("clock_dynamic","new_strong"),
      ("clock_dynamic","given_strong"),("clock_dynamic","clock_title_window"),
      ("clock_default","clock"),("clock_default","new_auto"),("new_auto","auto"),("given_auto","new_auto"),
      ("new_strong","strong"),("given_strong","new_strong"),("agent_dynamic","agent"),
      ("agent_dynamic","clock_dynamic"),("agent_dynamic","given_auto"),("agent_dynamic","given_strong"),
      ("agent_dynamic","agent_title_window"),("agent_dynamic","agent_no_data"),
      ("proof_default","agent"),("check_auto","same_auto"),("check_strong","same_strong"),
      ("agent_dynamic","paired"),("agent_dynamic","free"),("new_auto","regular"),("new_strong","regular"),
      ("new_auto","auto_title_window"),("direct_asked","direct_fixed"),("direct_asked","direct_given"),
      ("direct_asked","clock_dynamic"),("direct_given","direct_fixed"),("meter_dynamic","meter_default"),
      ("meter_trigger","meter_dynamic"),("meter_dynamic","regular"),("meter_trigger","regular"),
      ("agent_credit","clock_dynamic"),("agent_credit","strong_credit"),("agent_credit","given_credit"),
      ("agent_credit","regular"),("agent_credit","auto_credit"),("proof_credit","agent_dynamic"),
      ("proof_credit","regular"),("proof_credit","strong_credit"),("proof_credit","auto_credit"),
      ("auto_and_agent","new_strong"),("auto_and_agent","regular"),
      ("clock_dynamic_balanced","regular_balanced"),("clock_dynamic_balanced","new_auto_balanced"),
      ("clock_dynamic_balanced","given_auto_balanced"),("clock_dynamic_balanced","new_strong_balanced"),
      ("agent_dynamic_balanced","regular_balanced"),("agent_dynamic_balanced","new_auto_balanced"),
      ("agent_dynamic_balanced","new_strong_balanced"),("agent_credit_balanced","auto_credit_balanced"))
assert len(set(PAIRS))==len(PAIRS) and set(ALL)=={k for a in PAIRS for k in a}


def plans():
    assert validate_screen()["phases"]==SIZES and PLAN_SPECS.exists() and FORECAST.exists()
    expected=dict(arms=ALL,main=KEYS,pairs=PAIRS,coverage=sha(CATALOG),supplement=sha(UPDATE),
        requests=sha(TASK_LIST),parent=sha(FORECAST),sealed=sealed_versions(),
        version={p.name:sha(p) for p in sorted(WINDOW_CODE.glob("*.py"))},
        env=[sha(WINDOW_CODE/"run.sh"),sha(WINDOW_CODE/"requirements.txt")],
        model=REVISION,temperature=0,top_p=1,max_new_tokens=LIMIT,seed=SEED,seeds=SEEDS,
        strength=STRENGTH,maximum_odds=float(np.exp(LOSS_CAP)),max_read=1,
        skill=SCOPE,blocks=parent.BLOCKS,reps=parent.REPS,
        credit="For each resolved practice route, task and training seed, project the previous residual on the "
        "probability change, constrained to [0,1]. Freeze its weight before calibration. For a contest choose the "
        "larger practice Brier gain on the common training sample. Ties keep the first, with no new model call.",
        analysis="History-only exploration. Never train on calibration, previous reviews or paper outcomes. "
          "One shared calendar. Metrics are descriptive and not evidence of out-of-period improvement.")
    if not LOCKED.exists():
        assert not COMPLETE.exists() and not SCORES.exists() and not FROZEN.exists()
        publish(LOCKED,dict(utc=utc(),design=expected))
    assert digest(read(LOCKED)["design"])==digest(expected)
    return sha(LOCKED)


def raw(t,p,i):
    z=view(t)
    prior=z["p"][:,i]
    scores=answers()[t,p]
    q=query(t,p,i)
    selected=selections(t,p,i)
    result={}
    for name in (*DIRECT,*CHECKED,*HIDDEN):
        base=HIDDEN.get(name,name)
        key=selected[name]
        mode="read"
        if name in HIDDEN:mode="blank" if name=="agent_no_data" else "title"
        verdict="accepted" if key else "empty"
        if base in CHECKED:
            if impossible(q):verdict="impossible"
            elif not key and wants_interval(q) and pool(t,i,p,"asked"):verdict="no_overlap"
            elif key:
                assert not wants_interval(q) or overlap(t,i,key)
                verdict=("accepted","unsupported","outside")[scores[i,"check",key].argmax()]
        value=readout(prior,scores,i,key,verdict,mode)
        if not key or mode=="blank" or verdict!="accepted":np.testing.assert_array_equal(value,prior)
        result[name]=(value,key,verdict,base)
    return result


def fit(t):
    # The old, resolved practice segment is the inner calibration. No refits on assessed data.
    stats=TRACK/(t+".json")
    if not stats.exists():
        assert LOCKED.is_file() and not COMPLETE.exists() and not FROZEN.exists()
        v=view(t)
        ids=points(t,"practice")
        assert max(v["end"][ids])<min(v["times"][points(t,"cal")])
        y=labels(t,"fit")[ids]
        prior=v["p"][:,ids]
        delta=np.eye(prior.shape[-1])[y][None]-prior
        past=[raw(t,"practice",i) for i in ids]
        traces={}
        for arm in LEARNED.values():
            d=np.stack([e[arm][0] for e in past],axis=1)-prior
            denom=np.sum(d*d,axis=(1,2))
            numer=np.sum(d*delta,axis=(1,2))
            coeff=np.clip(np.divide(numer,denom,out=np.zeros_like(numer),where=denom>0),0.,1.)
            gain=(2*coeff*numer-coeff**2*denom)/(2*len(y))
            assert np.min(gain)>=-1.e-12
            traces[arm]=dict(n=len(y),active=int((d!=0).any((0,2)).sum()),scale=coeff.tolist(),
                             gain=float(np.mean(gain)),gain_by_seed=gain.tolist())
        publish(stats,dict(t=t,plan=sha(LOCKED),inference=sha(DONE),traces=traces,utc=utc()))
    result=read(stats)
    assert result["plan"]==sha(LOCKED) and result["inference"]==sha(DONE)
    return result["traces"]


def bundle(t,prior,training):
    v=view(t)
    ix=points(t,"cal")
    n=len(ix)
    p=np.empty((len(ALL),len(SEEDS),n,len(SPEC[t]["classes"])))
    docs=np.full((len(ALL),n),"",dtype="U36")
    verdict=np.full_like(docs,"")
    route=np.full_like(docs,"")
    for j,i in enumerate(ix):
        core=v["p"][:,i]
        records=raw(t,"cal",i)
        for arm in BASE:
            a=parent.ARMS.index(arm)
            records[arm]=tuple(prior[k][a,:,j] if k=="p" else prior[k][a,j] for k in ("p","docs","verdict","route"))
        for arm in (*LEARNED,*CONTEST):
            source=LEARNED.get(arm) or max(CONTEST[arm],key=lambda k:training[k]["gain"])
            full,key,reason,_=records[source]
            amount=np.array(training[source]["scale"])[:,None]
            value=core+amount*(full-core)
            if reason=="accepted" and not amount.any():reason="no_credit"
            records[arm]=value,key,reason,source
        for a,arm in enumerate(ALL):
            p[a,:,j],docs[a,j],verdict[a,j],route[a,j]=records[arm.removesuffix("_balanced")]
    pred=p.argmax(-1)
    for name in RETAIN:
        a=ALL.index(name+"_balanced")
        pred[a]=(v["off"][:,ix]+v["slope"][:,ix]*p[a]).argmax(-1)
    return dict(p=p,pred=pred,docs=docs,verdict=verdict,route=route,arms=ALL,seeds=SEEDS,
                ids=v["ids"][ix],dates=v["dates"][ix],times=v["times"][ix])


def check_data(t,z):
    ix=points(t,"cal")
    v=view(t)
    assert list(z["arms"])==list(ALL) and list(z["seeds"])==list(SEEDS)
    p=z["p"]
    assert p.shape==(len(ALL),len(SEEDS),len(ix),len(SPEC[t]["classes"]))
    for name in ("times","ids","dates"):np.testing.assert_array_equal(z[name],v[name][ix])
    assert (p>0).all() and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(-1),1.,atol=1.e-9)
    np.testing.assert_array_equal(p[0],v["p"][:,ix])
    np.testing.assert_array_equal(p[ALL.index("agent_no_data")],p[0])
    np.testing.assert_array_equal(z["pred"][ALL.index("regular_balanced")],v["pred"][:,ix])
    assert np.ptp(np.log(p/p[0]),axis=-1).max()<=LOSS_CAP+1.e-8
    assert ((p!=p[0]).any(axis=(1,3))<=(z["verdict"]=="accepted")).all()
    for j,i in enumerate(ix):
        for key in set(z["docs"][:,j])-{""}:
            assert key in pool(t,i,"cal","fixed")+pool(t,i,"cal","asked")
            assert valid(all_doc(key),PLACES[t],v["times"][i],v["end"][i])


def frozen():
    note=read(FROZEN)
    assert note["plan"]==plans() and note["input"]==sha(DONE)
    data={}
    for t in TASKS:
        f=FROZEN.parent/(t+".npz")
        assert sha(f)==note["files"][t] and sha(TRACK/(t+".json"))==note["credit"][t]
        with np.load(f,allow_pickle=False) as z:data[t]=dict(z)
        check_data(t,data[t])
    assert sum(len(z["ids"]) for z in data.values())==SIZES["cal"]
    return data


def freeze_all():
    if FROZEN.exists():return frozen()
    begin=monotonic()
    key=plans()
    assert not COMPLETE.exists() and not SCORES.exists()
    ref=parent.verify()
    verify_extra()
    answers()
    result={}
    credit={}
    for t in TASKS:
        data=bundle(t,ref[t],fit(t))
        check_data(t,data)
        credit[t]=sha(TRACK/(t+".json"))
        result[t]=save_npz(FROZEN.parent/(t+".npz"),**data)
        print(utc(),"frozen",t,flush=True)
    publish(FROZEN,dict(plan=key,files=result,credit=credit,input=sha(DONE),utc=utc(),n=SIZES["cal"],
        seconds=monotonic()-begin,calibration_labels=False,test=False))
    return frozen()
