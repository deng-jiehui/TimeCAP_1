"""Minimal, antisymmetric change to a fixed background from the same physical record."""
from change_model import *
from reader import apply
from proof_tests import STRENGTH,LOSS_CAP
from check_free import REPS,BLOCKS

# The same passage is reused across all comparisons. No future outcome or held calibration selects a policy.
CORE=("automatic","historical","calendar",*AGENTS,"given","partner")
FAMILIES=("raw","title","content","net","mirror")
EXTRA={"goal_checked":("overlap","mirror"),"auto_checked":("goal_auto","mirror"),
       "only_prose":("prose_only","mirror"),"only_numbers":("structured_only","mirror"),
       "no_expansion":("older","mirror"),"without_numbers":("ledger","prose"),
       "without_prose":("ledger","numbers"),"no_record":("ledger","none")}
LAYOUT={"regular":("","none"),**{r+"_"+v:(r,v)for v in FAMILIES for r in CORE},**EXTRA}
BALANCE=("regular","automatic_mirror","historical_mirror","calendar_mirror","ledger_mirror","unaided_mirror")
NAMES=(*LAYOUT,*(a+"_balanced" for a in BALANCE))
MAIN=tuple(("ledger_mirror",k)for k in ("regular","automatic_mirror","historical_mirror","calendar_mirror",
                 "partner_mirror","unaided_mirror","informed_mirror","revised_mirror","ledger_raw","ledger_content"))
ALSO=[("ledger_"+v,r+"_"+v)for v in FAMILIES for r in CORE if r!="ledger"]
ALSO+=[(a+"_"+v,"regular") for v in FAMILIES for a in CORE]
ALSO+=[("ledger_mirror",k)for k in EXTRA]+[("goal_checked","auto_checked"),("ledger_mirror","ledger_title"),
       ("ledger_mirror","ledger_net"),("ledger_content","ledger_raw"),("ledger_content","ledger_title"),
       ("ledger_net","ledger_raw"),("revised_mirror","informed_mirror"),("informed_mirror","unaided_mirror"),
       ("unaided_mirror","automatic_mirror"),("unaided_mirror","historical_mirror"),("informed_mirror","historical_mirror"),
       ("revised_mirror","historical_mirror"),("historical_raw","automatic_raw"),("goal_checked","regular")]
ALSO+=[("ledger_mirror_balanced",k+"_balanced") for k in BALANCE if k!="ledger_mirror"]
COMPARE=tuple(dict.fromkeys((*MAIN,*ALSO)))
assert set(NAMES)=={v for pair in COMPARE for v in pair}


def direction(key,role,evidence):
    """All numeric clauses share the exact original tokens and opposing order, including on automatic routes."""
    neutral=np.zeros_like(evidence["read",""])
    if not key or role=="none":return neutral,"not_used"
    def diff(a,b):
        return np.log(evidence[a,key])-np.log(evidence[b,key])
    if role=="raw":return np.log(evidence["read",key])-np.log(evidence["read",""]),"raw"
    if role=="title":return np.log(evidence["title",key])-np.log(evidence["read",""]),"title"
    if role=="content":return diff("read","title"),"content"
    d=one(key)
    if readable(d):
        if role=="numbers":return neutral,"removed_text"
        return diff("read","title"),"text"
    if role=="prose":return neutral,"removed_numbers"
    pairs=extract(d)
    if not pairs:return neutral,"unpaired"
    if not moved(pairs):
        np.testing.assert_array_equal(evidence["original",key],evidence["same",key])
        np.testing.assert_array_equal(evidence["original",key],evidence["opposite",key])
        return neutral,"unchanged"
    if role=="net":return diff("original","same"),"update"
    assert role in ("numbers","mirror")
    return .5*diff("original","opposite"),"update"


def calculation(p,js,bag):
    results={}
    for arm,(path,mode) in LAYOUT.items():
        uid=js[path] if path else ""
        if path in GATE and uid and int(bag["check",uid].argmax())!=0:
            status=("","unsupported","outside")[bag["check",uid].argmax()]
            value=p
        else:
            delta,status=direction(uid,mode,bag)
            value=apply(p,delta,STRENGTH,LOSS_CAP)
            if not uid:status="nothing" if arm=="regular" else "no_hit"
        if status in ("unsupported","outside","not_used","unpaired","unchanged","nothing","no_hit",
                      "removed_text","removed_numbers"):np.testing.assert_array_equal(value,p)
        results[arm]=value,uid,status,path
    return results


def schema():
    cfg=dict(base=sha(PREFLIGHT),preflight=sha(QUEST),assignment=sha(CHECKS),source=sha(INDEX_NOTE),parent=sha(CREDIT),
             code={f.name:sha(f) for f in sorted(DIR.glob("*.py"))},launcher=sha(DIR/"run.sh"),env=sha(DIR/"requirements.txt"),
             previous=sealed_versions(),seed=SEED,seeds=SEEDS,model=REVISION,top_p=1,temperature=0,tokens=LIMIT,
             alpha=STRENGTH,max_odds=float(np.exp(LOSS_CAP)),segments=screen()["totals"],eligibility=screen()["both"],
             names=NAMES,policies=LAYOUT,primary=MAIN,comparisons=COMPARE,blocks=BLOCKS,reps=REPS,
             claim="Forward slice of previous fitting data. Descriptive only. No original test or previously scored review.",
             intervention="Free text from identical routine inputs with optional advice. Compare the same request with and "
                "without numerical access to the source history. One item read per arm. For structured updates the "
                "primary effect is half the log probability difference between printed and reversed pairs. If no "
                "explicit pairs no update. For prose remove the effect of the corresponding title. Artificial controls "
                "never participate in indexing, query generation or target comparisons as factual evidence.")
    if not PACKAGE.exists():
        assert not PREDICTION.exists() and not FINISHED.exists()
        publish(PACKAGE,dict(utc=utc(),design=cfg))
    assert digest(read(PACKAGE)["design"])==digest(cfg)
    return sha(PACKAGE)


def assemble(t,lookup,bag):
    z=clock(t)
    ix=index(t,"forward")
    p=np.empty((len(NAMES),len(SEEDS),len(ix),len(SPEC[t]["classes"])))
    docs=np.full((len(NAMES),len(ix)),"",dtype="U32")
    route_=np.full_like(docs,"")
    verdict=np.full_like(docs,"")
    for j,i in enumerate(ix):
        result=calculation(z["p"][:,i],lookup[t][str(i)],bag[t,i])
        for a,arm in enumerate(NAMES):
            p[a,:,j],docs[a,j],verdict[a,j],route_[a,j]=result[arm.removesuffix("_balanced")]
    pred=p.argmax(-1)
    for arm in BALANCE:
        a=NAMES.index(arm+"_balanced")
        pred[a]=(z["off"][:,ix]+p[a]*z["slope"][:,ix]).argmax(-1)
    return dict(p=p,pred=pred,ids=z["ids"][ix],dates=z["dates"][ix],times=z["times"][ix],
               docs=docs,route=route_,verdict=verdict,arms=NAMES,seeds=SEEDS)


def validate_one(t,result):
    ix=index(t,"forward")
    z=clock(t)
    assert list(result["arms"])==list(NAMES) and list(result["seeds"])==list(SEEDS)
    for k in ("dates","ids","times"):np.testing.assert_array_equal(result[k],z[k][ix])
    p=result["p"]
    assert p.shape==(len(NAMES),len(SEEDS),len(ix),len(SPEC[t]["classes"]))
    assert np.isfinite(p).all() and (p>0).all()
    np.testing.assert_allclose(p.sum(-1),1.,atol=1.e-10)
    assert np.ptp(np.log(p/p[0]),axis=3).max()<=LOSS_CAP+1.e-9
    np.testing.assert_array_equal(p[0],z["p"][:,ix])
    np.testing.assert_array_equal(p[0],p[NAMES.index("no_record")])
    np.testing.assert_array_equal(result["pred"][NAMES.index("regular_balanced")],z["pred"][:,ix])
    for j,i in enumerate(ix):
        for key in set(result["docs"][:,j])-{""}:
            assert valid(one(key),PLACES[t],z["times"][i],z["end"][i])


def verified_prediction():
    v=read(PREDICTION)
    assert v["input"]==sha(COMPLETE_READ) and v["design"]==schema()
    bank={}
    for t,g in v["predictions"].items():
        item=PREDICTION.parent/(t+".npz")
        assert sha(item)==g
        with np.load(item,allow_pickle=False) as a:bank[t]=dict(a)
        validate_one(t,bank[t])
    assert list(bank)==list(TASKS)
    assert sum(len(x["ids"])for x in bank.values())==screen()["totals"]["forward"]
    return bank


def freeze():
    if PREDICTION.exists():return verified_prediction()
    start=monotonic()
    assert not FINISHED.exists()
    signature_=schema()
    chosen=enroll()["traces"]
    bag=response_data()
    outputs={}
    for t in TASKS:
        result=assemble(t,chosen,bag)
        validate_one(t,result)
        outputs[t]=save_npz(PREDICTION.parent/(t+".npz"),**result)
        print(utc(),"sealed",t,len(result["ids"]))
    publish(PREDICTION,dict(utc=utc(),seconds=monotonic()-start,predictions=outputs,
         input=sha(COMPLETE_READ),design=signature_,labels=False,endpoint=False))
    return verified_prediction()
