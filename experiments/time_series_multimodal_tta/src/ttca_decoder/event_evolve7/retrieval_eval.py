"""A fixed, common reader; interventions on lead generation, passage, history or body, one record at a time."""
from retrieval_credit import *
from check_free import REPS,BLOCKS
from scores import correct_test
from change_cases import history_score
import csv

BASE_ROUTES=("auto","historical",BASIC)
LEARNED=(EVIDENCE,NOISE,FIXED,PRIZE)
SHARED=("auto",BASIC,PRIZE)
DIRECT=(*BASE_ROUTES,*LEARNED)
INTERVENTIONS=("static","prose","records")
MODES=("raw","title","content","answered","cited","verified","remove_text","remove_records")


def routes(s):
    assert s in TARGETS
    return (*BASE_ROUTES,*(LEARNED if s=="later" else (PRIZE,)))


def names(s):
    result={"regular":("","none")}
    for route in routes(s):
        for kind in MODES:
            if kind!="raw" and kind!="verified" and route not in SHARED:continue
            arm=route if kind=="raw" else route+"_"+kind
            result[arm]=(route,kind)
    for route in SHARED:
        for kind in INTERVENTIONS:result[route+"_"+kind]=(route+"_"+kind,"raw")
    result["disabled"]=(PRIZE,"none")
    for route in routes(s):result[route+"_balanced"]=(route,"raw")
    result["regular_balanced"]=("","none")
    return result


def primary(s):
    main=[(PRIZE,a)for a in ("regular","auto","historical",BASIC)]
    if s=="later":main+=[(PRIZE,a)for a in (EVIDENCE,NOISE,FIXED)]
    main+=[("impact_balanced",a+"_balanced")for a in ("regular","auto",BASIC)]
    if s=="later":main+=[("impact_balanced",FIXED+"_balanced")]
    main+=[("impact_prose","cold_prose"),("impact_prose","auto_prose")]
    return tuple(main)


def paired(s):
    arms=names(s)
    extra=[(n,"regular_balanced" if n.endswith("_balanced")else "regular")for n in arms
           if n not in ("regular","regular_balanced")]
    extra+=[(PRIZE,n)for n in arms if not n.endswith("_balanced") and n!=PRIZE]
    extra+=[("impact_balanced",n)for n in arms if n.endswith("_balanced")and n!="impact_balanced"]
    extra+=[("impact_"+m,k+"_"+m)for k in ("cold","auto")for m in (*MODES[1:],*INTERVENTIONS)]
    extra+=[("impact_verified",k+"_verified")for k in routes(s)if k!=PRIZE]
    if s=="later":
        extra+=[("offline","placebo"),("offline","support"),("support","cold"),
              ("offline_balanced","placebo_balanced"),("offline_balanced","support_balanced")]
    extra += [("cold","auto"),("historical","auto"),("cold","historical")]
    out=tuple(dict.fromkeys((*primary(s),*extra)))
    assert {k for p in out for k in p}==set(arms)
    return out


@lru_cache(maxsize=1)
def experience():
    # Same earlier record, same seed-independent reward. Historical order without a 9B query.
    source=defaultdict(lambda:defaultdict(list))
    seen=set()
    qualified=scope()
    for s in EPOCHS:
        feedback(s)
        for row in csv.DictReader((CREDITS/s/"assignments.csv").open()):
            if row["task"] not in qualified or not row["uid"] or row["route"] not in (*COLD,"auto"):continue
            key=(row["id"],row["uid"],row["passage"])
            if key in seen:continue
            seen.add(key)
            source[row["source"]][row["id"]].append(float(row["impact"]))
    return {k:history_score([np.mean(a) for a in by_id.values()])for k,by_id in source.items()}


def lead(t,s,i,name,q,topic,status):
    yield rowmeta(t,s,i,name,q,topic,status)
    for mode in INTERVENTIONS:
        yield rowmeta(t,s,i,name+"_"+mode,q,topic,status,policy=mode)


def series(source,seed):
    base=source.split("_")[0]
    return new_tag(base,seed)+source[len(base):] if base in LEARNED else source


def final_rows(s):
    assert PLAN.exists() and s in TARGETS
    attach()
    variants=batch(s)
    weights=experience()
    rows=[]
    for n,(t,i) in enumerate(queries(s)):
        q=auto(t,data(t,s),i)
        rows.extend(lead(t,s,i,"auto",q,"","search"))
        rows.append(rowmeta(t,s,i,"historical",q,"","search",history=weights))
        for v in variants:
            x=v[n]
            assert i==x["i"] and t==x["task"]
            info=(x["tag"],text_of(x),x["topic"],x["status"])
            if x["tag"].split("_")[0]in SHARED:rows.extend(lead(t,s,i,*info))
            else:rows.append(rowmeta(t,s,i,*info))
    return rows


def lookup(s,req):
    keys={(r["task"],r["i"],r["route"]):r for r in req}
    assert len(keys)==len(req)
    for t,i in queries(s):
        for k in (*routes(s),*(r+"_"+m for r in SHARED for m in INTERVENTIONS)):
            for seed in SEEDS:
                doc=keys[t,i,series(k,seed)]
                assert doc["id"]==data(t,s)["ids"][i]
                if k.endswith("_static"):assert doc["uid"]==keys[t,i,series(k[:-7],seed)]["uid"]
                if k.endswith("_prose"):assert not doc["uid"] or doc["text"]
                if k.endswith("_records"):assert not doc["uid"] or not doc["text"]
                if not doc["uid"]:assert doc["slot"]==-1
    return keys


def effect(prior,r,values,mode,support):
    if r is None:return prior,"regular"
    if not r["uid"]:return prior,r["status"] if r["status"]!="search"else "no_hit"
    if mode=="none":return prior,"disabled"
    if mode=="remove_text" and r["text"]:return prior,"masked_text"
    if mode=="remove_records" and not r["text"]:return prior,"masked_record"
    if mode in ("answered","verified")and not support["agrees"]:return prior,"not_answered"
    if mode in ("cited","verified")and not support["quoted"]:return prior,"no_excerpt"
    if mode=="content":
        keys=r["keys"]
        diff=np.log(values[keys["read"]])-np.log(values[keys["title"]])
        value=apply(prior,diff,STRENGTH,LOSS_CAP)
    else:
        assert mode in MODES
        value=update(prior,r,values,"title" if mode=="title" else "read")
    if np.array_equal(value,prior):return prior,"identical"
    return value,"updated"


def assemble(t,s,rs,values):
    z=data(t,s)
    policies=names(s)
    n=len(z["ids"])
    shape=(len(policies),len(SEEDS),n)
    probs=np.empty((*shape,len(SPEC[t]["classes"])),float)
    docs=np.full(shape,"",dtype="U30")
    replies=np.full(shape,"",dtype="U28")
    pages=np.full(shape,-1,dtype=int)
    decision=np.empty(shape,dtype=int)
    scored={k:info(row,values)for k,row in rs.items() if k[0]==t}
    for j,(arm,(path,mode)) in enumerate(policies.items()):
        for i in range(n):
            for b,seed in enumerate(SEEDS):
                key=(t,i,series(path,seed))
                r=rs.get(key)
                assert (r is None)==(not path)
                value,reason=effect(z["p"][b,i],r,values,mode,scored.get(key))
                assert (reason=="updated")==bool(np.any(value!=z["p"][b,i]))
                probs[j,b,i]=value
                replies[j,b,i]=reason
                if path:
                    docs[j,b,i]=r["uid"]
                    pages[j,b,i]=r["slot"]
        if arm.endswith("_balanced"):
            decision[j]=(z["off"]+z["slope"]*probs[j]).argmax(-1)
        else:decision[j]=probs[j].argmax(-1)
    return dict(p=probs,pred=decision,docs=docs,slot=pages,replies=replies,arms=list(policies),seeds=SEEDS,
            ids=z["ids"],dates=z["dates"],times=z["times"],end=z["end"])


def consistency(t,s,d):
    z=data(t,s)
    choices=list(names(s))
    assert list(d["arms"])==choices and list(d["seeds"])==list(SEEDS)
    p=d["p"]
    assert p.shape==(len(choices),3,len(z["ids"]),len(SPEC[t]["classes"]))
    for key in ("ids","dates","times","end"):np.testing.assert_array_equal(d[key],z[key])
    np.testing.assert_array_equal(p[0],z["p"])
    np.testing.assert_array_equal(p[0],p[choices.index("disabled")])
    assert np.isfinite(p).all() and np.min(p)>0
    np.testing.assert_allclose(p.sum(-1),1.,atol=1.e-10)
    assert np.ptp(np.log(p/p[0]),axis=-1).max()<=LOSS_CAP+1.e-9
    assert (np.any(p!=p[0],axis=-1)==(d["replies"]=="updated")).all()
    if s=="later":
        warm=frozen_matrix("policy",t,"background")["warm"]
        original=Engine(warm,p[0]).decide(p[:1])[0]
        np.testing.assert_array_equal(d["pred"][choices.index("regular_balanced")],original)
    for i in range(len(d["ids"])):
        assert set(d["docs"][:,:,i].ravel())<=set(all_keys(t,s,i))|{""}
    for j,(arm,(path,mode)) in enumerate(names(s).items()):
        if arm.endswith("_balanced"):
            np.testing.assert_array_equal(p[j],p[choices.index(arm.removesuffix("_balanced"))])
        else:np.testing.assert_array_equal(d["pred"][j],p[j].argmax(-1))
    return True
