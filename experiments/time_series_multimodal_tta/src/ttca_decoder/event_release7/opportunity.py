"""The search alternative has to earn its single read relative to the actual automatic proposal."""
from offer import *
from check_base import vote
from calibrate import vector
from scores import table
from passages import readable
from analogs import neighborhood

# Pick the common automatic reference on the earlier calibration alone.
BASES=("regular",*AUTOMATIC,"agent")
OTHER=("automatic","before","after","selective","automatic_pair","topic_pair","agent_title",
       "selective_title","agent_core","automatic_core","selective_core","selective_skip","automatic_skip",
       "skip_all","selective_numeric","automatic_numeric","regular_balanced","selective_balanced",
       "agent_balanced","automatic_balanced","selective_no_payload","fixed_topic","pooled")
ARMS=BASES+OTHER
PRIMARY=(("selective","regular"),("selective","automatic"),("selective","automatic_pair"),
         ("selective","agent"),("agent","automatic"))
EXTRA=(("agent","regular"),("automatic","regular"),("selective","auto"),("agent","auto"),
       ("selective","experienced"),("agent","experienced"),("selective","before"),("selective","after"),
       ("before","automatic"),("after","automatic"),("selective","topic_pair"),
       ("agent","agent_title"),("selective","selective_title"),("selective","selective_core"),
       ("agent","agent_core"),("automatic","automatic_core"),("selective_core","automatic_core"),
       ("agent_core","automatic_core"),("selective","selective_no_payload"),
       ("selective","selective_numeric"),("automatic","automatic_numeric"),("selective_numeric","automatic_numeric"),
       ("selective_skip","automatic_skip"),("selective_skip","regular"),("selective_skip","selective"),
       ("selective_balanced","regular_balanced"),("selective_balanced","automatic_balanced"),
       ("agent_balanced","automatic_balanced"),("selective","credit"),("selective","fixed_topic"),
       ("selective","skip_all"),("selective","topic"),("selective","relevance"),("selective","advantage"),
       ("selective","plain"),("agent","credit"),("automatic_pair","regular"),("selective","pooled"))
PAIRS=PRIMARY+EXTRA
assert len(set(ARMS))==len(ARMS) and len(set(PAIRS))==len(PAIRS)
assert {k for pair in PAIRS for k in pair}<=set(ARMS)
BLANK=("","")
EVAL=RUN/"calibration"


def policy_margin(history,proposal,base):
    # Uses only old outcomes. The current query, hit list, and values are still hidden.
    num=0.
    den=1.
    for w,r in history:
        if r["n"]<2:continue
        a,b=r["offers"][proposal],r["offers"][base]
        num+=w*(a["gain"]-b["gain"])
        den+=w
    return num/den


def pair_margin(history,challenge,baseline):
    # Compare historical sources within the SAME earlier origin whenever both were available.
    # Only source identity, not the value in the current document, participates in this step.
    lhs,rhs=by_source(challenge),by_source(baseline)
    if not lhs or not rhs or lhs==rhs:return 0.,0
    num=0.
    den=1.
    n=0
    for w,r in history:
        gained=r["credit"]
        if lhs in gained and rhs in gained:
            num+=w*(gained[lhs]-gained[rhs])
            den+=w
            n+=1
    return num/den,n


def book_routes(t,phase,i,baseline,expanded=True):
    casebook=training(t)
    broad=list(predecessor(t,i,casebook))
    # Use the established rank kernel. A flat average can make the switch constant for a whole task.
    local=neighborhood(-np.array([w for w,_ in broad]))
    prev=[(w,r) for w,(_,r) in zip(local,broad,strict=True)]
    multiple=len(options(t,i,expanded))>=2
    prior=policy_margin(prev,"agent",baseline)
    ask=multiple and prior>0.
    # Simulate every arm on the same state. Counterfactual queries for the unconditional arm
    # are generated even when the selective route would not have called the model.
    candidates=offers(t,i,phase,expanded,casebook)
    default=candidates[baseline]
    challenger=candidates["agent"]
    margin,matches=pair_margin(prev,challenger,default)
    replace=ask and margin>0.
    pool=multiple and policy_margin(broad,"agent",baseline)>0. and pair_margin(broad,challenger,default)[0]>0.
    decision=challenger if replace else default
    # Same two-stage operation using a deterministic text prompt or an empirical score challenger.
    def alternate(name):
        p=policy_margin(prev,name,baseline)
        q=candidates[name]
        return q if multiple and p>0 and pair_margin(prev,q,default)[0]>0 else default
    credit=held_credit(t,i,casebook)
    def accept(d):
        return d if credit.get(by_source(d),0.)>0. else BLANK
    answer=dict(candidates,regular=BLANK,automatic=default,selective=decision,
         before=challenger if ask and challenger[0] else default,after=challenger if margin>0 else default,
         pooled=challenger if pool else default,
         automatic_pair=alternate("credit" if baseline!="credit" else "experienced"),topic_pair=alternate("topic"),selective_skip=accept(decision),
         automatic_skip=accept(default),skip_all=accept(candidates["credit"]),
         selective_numeric=decision,automatic_numeric=default,agent_title=challenger,selective_title=decision,
         regular_balanced=BLANK,agent_balanced=challenger,automatic_balanced=default,selective_balanced=decision,
         selective_no_payload=decision,fixed_topic=candidates["topic"] if multiple else default)
    meta=dict(eligible=multiple,ask=ask,prior=prior,margin=margin,paired_history=matches,replace=replace,
             different=challenger[0]!=default[0],offered=challenger[0],ordinary=default[0])
    assert not replace or (decision[0] and decision[0]!=default[0] and matches>0)
    return answer,meta


def all_routes(t,phase,i,baseline):
    routes,meta=book_routes(t,phase,i,baseline)
    limited,_=book_routes(t,phase,i,baseline,False)
    for k in ("agent","automatic","selective"):routes[k+"_core"]=limited[k]
    assert set(routes)==set(ARMS)
    ids={d["uid"] for d in options(t,i)}
    assert {v[0] for v in routes.values()}<=(ids|{""})
    for name in ("_numeric","_balanced","_no_payload","_title"):
        assert routes["selective"+name]==routes["selective"]
    return routes,meta


def infer(t,phase,i,arm,hit):
    uid,q=hit
    p=state(t)["p"][:,i]
    if not uid:return p,"no_record"
    if arm.endswith("_no_payload"):return p,"stripped"
    if arm.endswith("_numeric") and readable(page(uid)):return p,"non_numeric"
    if arm.endswith("_title"):
        if not readable(page(uid)):return p,"no_measurement"
        with patch.multiple(prose,matrix=encoded,record=page,prior_panel=lambda t,p:context(t,p)[:4]):
            v=prose.observe(t,phase,int(i),uid,q,"header")[0]
        return apply(p,v,STRENGTH,LOSS_CAP),"headline"
    if q==SPEC[t]["question"]:
        # Already indexed through the task query in the original embedding store.
        vec(formatted(q))
    return prediction(t,phase,int(i),uid,q),"prose" if readable(page(uid)) else "numeric"


def predictions(t,phase,baseline):
    z=state(t)
    keys=locations(t,phase)
    ref=z["p"][:,keys]
    m,n=len(ARMS),len(keys)
    result=np.empty((m,*ref.shape))
    docs=np.full((m,n),"",dtype="U26")
    mode=np.full((m,n),"",dtype="U18")
    cues=[]
    for j,idx in enumerate(keys):
        i=int(idx)
        routes,meta=all_routes(t,phase,i,baseline)
        for a,name in enumerate(ARMS):
            uid,_=routes[name]
            estimate,cue=infer(t,phase,i,name,routes[name])
            if uid:assert page(uid)["ts"]<=z["times"][i]
            else:np.testing.assert_array_equal(estimate,ref[:,j])
            result[a,:,j]=estimate
            docs[a,j]=uid
            mode[a,j]=cue
        if not meta["replace"]:
            np.testing.assert_array_equal(result[ARMS.index("selective"),:,j],result[ARMS.index("automatic"),:,j])
        cues.append(dict(task=t,id=str(z["ids"][i]),**meta))
    assert np.isfinite(result).all() and (result>0).all()
    np.testing.assert_allclose(result.sum(-1),1.,atol=1.e-10)
    assert np.ptp(np.log(result/ref),axis=-1).max()<=LOSS_CAP+1e-10
    for name in ("regular","selective_no_payload"):np.testing.assert_array_equal(result[ARMS.index(name)],ref)
    pred=result.argmax(-1)
    if phase=="cal":
        off,slope=[load(t)[k][:,keys] for k in ("off","slope")]
    else:
        from coefficients_late import coefficients_for
        off,slope=coefficients_for(t)
    for a,k in enumerate(ARMS):
        if k.endswith("_balanced"):pred[a]=(off+slope*result[a]).argmax(-1)
    np.testing.assert_array_equal(pred[ARMS.index("regular_balanced")],z["pred"][:,keys])
    return dict(ids=z["ids"][keys],dates=z["dates"][keys],p=result,pred=pred,docs=docs,mode=mode,
                times=z["times"][keys],arms=ARMS,seeds=SEEDS),cues
