"""One frozen CPU intervention on the transfer from reports to posterior probabilities."""
from argparse import ArgumentParser
from time import monotonic
import numpy as np
from gate_io import (HOME,OUT,PRIOR,PARENT,LOCK,FREEZE,AUDIT,TASKS,SEEDS,LEARN,CHECK,
                     pinned,inside,matrix,read,sha,save_npz,labels,publish,digest,utc,prediction,SEED)
from evidence_bound import apply,DECAY_HOURS
from response_model import Cases,fit,reading,posterior
from decision_credit import coefficients,path,train_one,conservative_effect
from prior_adjust import adjusted
from conditional_news import raw,ordinary
from batch_decision import Engine
from effects import update

SOURCES=("audit.py","gate_io.py","evidence_bound.py","replay.py","evaluate.py","run.sh","requirements.txt")
PLANS=("active","equal","auto","masked","first","same")
OLD=tuple("legacy_"+k for k in PLANS)
NEW=tuple("bounded_"+k for k in PLANS)
ARMS=("semantic","base","strong_auto")+OLD+NEW+("rolling_legacy","rolling_bounded")
PRIMARY=(("bounded_active","legacy_active"),("bounded_active","base"),
         ("bounded_active","bounded_equal"),("bounded_active","bounded_masked"))
EXTRA=(("bounded_active","bounded_auto"),("bounded_active","bounded_first"),
       ("bounded_active","bounded_same"),("bounded_active","semantic"),
       ("bounded_active","strong_auto"),("legacy_active","base"),("legacy_active","legacy_equal"),
       ("legacy_active","legacy_masked"),("legacy_active","legacy_same"),("legacy_active","legacy_first"),
       ("bounded_equal","legacy_equal"),("bounded_auto","legacy_auto"),("bounded_equal","base"),
       ("rolling_bounded","rolling_legacy"),("rolling_bounded","base"),("strong_auto","base"))
PAIR=PRIMARY+EXTRA
PARENTS=("inner_heads","inner_credit","inner_norms")


def lock():
    if LOCK.exists():
        return validate()
    cfg=pinned()
    prev=read(AUDIT)
    assert prev["code"]==sha(HOME/"audit.py") and prev["parent"]==sha(PARENT)
    assert prev["sums"]["moved_despite_d"]>0
    for f,h in prev["files"].items():
        assert sha(OUT/f)==h
    parts={}
    reuse={}
    for t in TASKS:
        ops=cfg["plans"][t]
        assert ops["prior"]=="local" and ops["last"]["selected"]=="surprise_auto"
        assert ops["credit"]["credit"]["settings"]==dict(policy="adaptive",reader="joint",strength=1.)
        assert ops["credit"]["auto"]["settings"]==dict(policy="two_steps",reader="transfer",strength=1.5,arm="auto")
        z=matrix("policy",t,"background")
        parts[t]={p:dict(count=len(inside(t,p)),ids=digest(z["ids"][inside(t,p)].tolist()),
                      first=str(z["dates"][inside(t,p)][0]),last=str(z["dates"][inside(t,p)][-1]))
                  for p in (LEARN,CHECK)}
        refs=[PRIOR/"policy"/d/(t+".json") for d in PARENTS]
        if any(p.exists() for p in refs):
            reuse[t]={str(p.relative_to(PRIOR)):sha(p) for p in refs}
    assert sum(e[LEARN]["count"] for e in parts.values())==631
    assert sum(e[CHECK]["count"] for e in parts.values())==643
    prior=OUT/"before_fix/protocol.json"
    fix=None
    if prior.exists():
        original=read(prior)
        assert original["code"]["replay.py"]==sha(prior.with_name("replay.py"))
        assert original["audit"]==sha(AUDIT) and original["parent"]==sha(PARENT)
        assert original["parts"]==parts and original["arms"]==list(ARMS)
        assert all(original["code"][f]==sha(HOME/f) for f in SOURCES if f!="replay.py")
        fix=dict(parent=sha(prior),reason="Supply unused trust field required by the residual reader API; "
                   "no forecasts or check outcomes before fix.")
    publish(LOCK,dict(api_fix=fix,parent=sha(PARENT),audit=sha(AUDIT),code={f:sha(HOME/f) for f in SOURCES},
        seeds=SEEDS,seed=SEED,reused=reuse,parts=parts,arms=ARMS,actions=PLANS,primary=PRIMARY,comparisons=PAIR,
        decoder="past decisions held fixed at no-event values; common model across arms",
        other="also retain both actual rolling trajectories",blocks=cfg["blocks"],reps=cfg["draws"],
        modification="Project inherited learned increments onto the A/B or ternary C direction. "
         "Abstain on ties, D, binary C and contrary projections. Cap using top-two margin and age. "
         "Average accepted contributions only. No outcome-dependent parameter or threshold selection.",
        decay=DECAY_HOURS,hyperparams="inherited local prior, adaptive / joint / 1, lag 64, budget 2",
        scope="original training only; reuse the historical inner calibration as a diagnostic, never an independent test",
        generation="no new generation; matching frozen Qwen3.5-9B prompts, T=0, top_p=1, cap=48",
        deployment=False,utc=utc()))
    return validate()


def validate():
    meta=read(LOCK)
    assert meta["parent"]==sha(PARENT) and meta["audit"]==sha(AUDIT)
    assert all(meta["code"][name]==sha(HOME/name) for name in SOURCES)
    for row in meta["reused"].values():
        assert all(sha(PRIOR/f)==h for f,h in row.items())
    pinned()
    return meta


def support(t,conf):
    """Keep all existing weights immutable. Derive missing heads only for unscreened controls."""
    m=OUT/"early"/(t+".npz")
    record=m.with_suffix(".json")
    if record.exists():
        rec=read(record)
        expected=[sha(LOCK)]
        if conf.get("api_fix"):
            expected.append(conf["api_fix"]["parent"])
        assert rec["lock"] in expected and rec["data"]==sha(m)
        with np.load(m,allow_pickle=False) as z:
            return dict(z)
    start=monotonic()
    early=inside(t,LEARN)
    y=labels(t,LEARN)
    b=matrix("policy",t,"background")
    if t in conf["reused"]:
        previous,policy,norms=[matrix("policy",t,name) for name in PARENTS]
        for pack in (previous,policy,norms):
            np.testing.assert_array_equal(pack["ids"],b["ids"][early])
            np.testing.assert_array_equal(pack["seeds"],SEEDS)
        np.testing.assert_array_equal(previous["labels"],y)
        np.testing.assert_array_equal(previous["history"],b["p"][0][:,early])
        weights={j:previous[j] for j in ("memory","loc","rate")}
        params={j:v for j,v in policy.items() if j.startswith("utility_")}
        cov={j:norms[j] for j in ("expected","size")}
        mode="reuse_prior_weights"
    else:
        c=Cases("policy",t,early)
        reader=[fit(c,y,s) for s in range(3)]
        weights={j:np.stack([line[j] for line in reader]) for j in ("memory","loc","rate")}
        off,slope=coefficients(Engine(b["warm"],c.p),c.p)
        e=conservative_effect(c,t)
        heads=[train_one(c,p,y,off[s],slope[s],e,True) for s,p in enumerate(c.p)]
        params={"utility_"+k:np.stack([h[k] for h in heads]) for k in heads[0]}
        cov=dict(size=c.size,expected=np.stack([raw(c,c.pair(3),e),raw(c,c.pair(3,4),e)]))
        mode="complete_negative_control"
    data=dict(ids=b["ids"][early],seeds=SEEDS,history=b["p"][0][:,early],labels=y,**weights,**params,**cov)
    h=save_npz(m,**data)
    publish(record,dict(task=t,lock=sha(LOCK),source=mode,utc=utc(),data=h,n=len(y),seconds=monotonic()-start))
    return data


def routes(c,model,s):
    a=path(c,c.p[s],model,s,"adaptive")
    mask=path(c,c.p[s],model,s,"adaptive",masked=True)
    lead=c.pair(a[:,0])
    eq=c.pair(np.where(a[:,0]>=0,3,-1),np.where(a[:,1]>=0,4,-1))
    same=c.pair(a[:,0],np.where(a[:,1]>=0,5,-1))
    np.testing.assert_array_equal(a>=0,eq>=0)
    np.testing.assert_array_equal(a>=0,same>=0)
    np.testing.assert_array_equal(a[:,0],mask[:,0])
    assert np.all((a[:,1]<0)|(a[:,0]==0))
    return np.stack([a,eq,c.pair(3,4),mask,lead,same])


def build(t,conf):
    f=OUT/"predictions"/(t+".npz")
    if f.with_suffix(".json").exists():
        note=read(f.with_suffix(".json"))
        assert note["data"]==sha(f) and note["lock"]==sha(LOCK)
        return
    start=monotonic()
    m=support(t,conf)
    ix=inside(t,CHECK)
    b=matrix("policy",t,"background")
    c=Cases("policy",t,ix)
    assert not set(c.ids).intersection(m["ids"]) and digest(c.ids.tolist())==conf["parts"][t][CHECK]["ids"]
    hist=m["history"].mean(0)[-64:]
    # 'local' never uses fitted logistic coefficients. Supply zeros as a dimensioned placeholder.
    model=dict(history=m["history"],labels=m["labels"],beta=np.zeros((3,c.k+1)))
    base,warm=adjusted(c.p,hist,model,"local")
    eng=Engine(warm,base)
    off,slope=coefficients(eng,base)
    semact=Engine(hist,c.p).decide(c.p[None])[0]
    direct=matrix("policy",t,"impact")["logits"][ix]
    shared=conservative_effect(c,t)
    columns=np.stack([routes(c,m,s) for s in range(3)],axis=1)
    new=np.empty((len(PLANS),*base.shape))
    legacy=np.empty_like(new)
    auto=np.empty_like(base)
    meta={}
    for s,p in enumerate(base):
        params={k:m[k][s] for k in ("memory","loc","rate")}
        # The archived joint reader computes its unused trust branch even for residual-only calls.
        # Only loc, memory and rate enter the returned residual. See test_gate.test_reader_api.
        params["trust"]=np.zeros(5)
        effect=.5*(shared+reading(c,p,params,"residual"))
        ref=ordinary(c.p[s],dict(p=m["history"],size=m["size"],expected=m["expected"]),s)
        broad=columns[PLANS.index("auto"),s]
        auto[s]=update(p,1.5*(raw(c,broad,shared)-ref[(broad>=0).sum(1),c.i]))
        for j,cols in enumerate(columns[:,s]):
            # All retrieval decisions are fixed before either branch gets the selected reports.
            age=c.get(c.age,cols,np.inf)
            logits=c.get(direct,cols)
            doc=c.get(c.doc,cols,-1)
            if not np.all((doc[:,0]!=doc[:,1])|(doc[:,1]<0)):
                raise ValueError("duplicate article")
            legacy[j,s]=posterior(c,p,cols,effect,1.)
            new[j,s],details=apply(p,logits,age,c.get(effect,cols))
            details.update(age=age,documents=doc)
            for k,v in details.items():
                if k not in meta:
                    meta[k]=np.empty((len(PLANS),3,*v.shape),v.dtype)
                meta[k][j,s]=v
    stack=np.concatenate([np.stack([c.p,base,auto]),legacy,new,legacy[:1],new[:1]])
    act=(off+slope*stack).argmax(-1)
    act[0]=semact
    act[-2:]=eng.decide(stack[-2:])
    for j,a in enumerate(NEW):
        k=ARMS.index(a)
        no=np.all(meta["delta"][j]==0.,axis=-1)
        np.testing.assert_array_equal(act[k][no],act[ARMS.index("base")][no])
        np.testing.assert_array_equal(stack[k][no],base[no])
    assert np.isfinite(stack).all() and len(ARMS)==len(stack)
    np.testing.assert_allclose(stack.sum(-1),1.,atol=1.e-10,rtol=0)
    data=dict(ids=c.ids,dates=b["dates"][ix],times=b["times"][ix],seeds=SEEDS,p=stack,pred=act,arms=ARMS,
              plans=PLANS,columns=columns,**meta)
    sig=save_npz(f,**data)
    publish(f.with_suffix(".json"),dict(lock=sha(LOCK),task=t,n=c.n,data=sig,utc=utc(),seconds=monotonic()-start,
                     early=sha(OUT/"early"/(t+".json"))))
    print(utc(),t,c.n,"frozen",sig[:12],flush=True)


def issue():
    conf=validate()
    if FREEZE.exists():
        for t in TASKS:
            prediction(t)
        return
    for t in TASKS:
        build(t,conf)
    files={t:sha(OUT/"predictions"/(t+".npz")) for t in TASKS}
    notes={t:sha(OUT/"predictions"/(t+".json")) for t in TASKS}
    publish(FREEZE,dict(lock=sha(LOCK),files=files,receipts=notes,n=643,utc=utc(),check_labels_used=False))
    print("Sealed",sha(FREEZE))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("step",choices=("lock","issue","check"))
    arg=cli.parse_args()
    if arg.step=="lock":
        lock()
    elif arg.step=="issue":
        issue()
    else:
        validate()
        for name in TASKS:
            prediction(name)
        print("verified 643, 7 tasks",sha(FREEZE))
