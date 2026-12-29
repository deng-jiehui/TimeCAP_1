"""Same-sample diagnostics for every assignment. Keep cutoff, matching and exact fallbacks auditable."""
from change_response import *
from scores import correct_test
from clock_query import markers


def record_requests(out,t,lookup):
    z=clock(t)
    cuts=index(t,"forward")
    for i in cuts:
        group=lookup[t][str(i)]
        cut=int(z["times"][i])
        for path in AGENTS:
            q=request(t,i,path)
            key=group[path]
            meta=questions(t,path)[i]
            assert meta["id"]==z["ids"][i] and meta["i"]==i
            assert (meta["status"]=="search")==bool(q)
            if not q:assert not key
            row=dict(task=t,id=z["ids"][i],cut=cut,route=path,query=q,status=meta["status"],
                   available=len(choices(t,i)),hours=hours(q,default(t,i)),default_hours=default(t,i),
                   changed_query=int(q!=request(t,i,"unaided")),contradiction=int(impossible(q)),
                   needs_interval=int(wants_interval(q)),**markers(q,cut),uid=key,
                   aligned=int(bool(key and documented(one(key),cut,z["end"][i],PLACES[t]))),
                   changed_hit=int(key!=group["unaided"]),different_auto=int(key!=group["automatic"]),
                   source=one(key)["source"] if key else "",new=int(key in catalogue()["docs"]))
            out["requests"].append(row)


def _contrast(before,after):
    d=(after-before).mean(0)
    return float(np.abs(d).sum()*.5),float(d[-1])


def evidence_tests(out,t,lookup,bag):
    z=clock(t)
    for i in index(t,"forward"):
        group=lookup[t][str(i)]
        cut=int(z["times"][i])
        r=bag[t,i]
        base=z["p"][:,i]
        for k in sorted(set(group.values())-{""}):
            d=one(k)
            assert valid(d,PLACES[t],cut,z["end"][i]) and d["ts"]<=cut
            changes=extract(d)
            row=dict(task=t,id=z["ids"][i],uid=k,source=d["source"],kind=d["kind"],cut=cut,
                  issued=int(d["ts"]),url=d["url"],new=int(k in catalogue()["docs"]),
                  text=int(readable(d)),pairs=len(changes),moving=int(moved(changes)),
                  zero=int(d["level"][2]==0) if d["source"]==METER else "",
                  traces=d["level"][3] if d["source"]==METER else "",
                  prior=base.mean(0).tolist(),**{p:int(v==k) for p,v in group.items()})
            for mode in FAMILIES:
                step,reason=direction(k,mode,r)
                after=apply(base,step,STRENGTH,LOSS_CAP)
                width,last=_contrast(base,after)
                if mode in ("net","mirror") and not readable(d) and not moved(changes):
                    np.testing.assert_array_equal(base,after)
                row.update({mode+"_size":width,mode+"_last":last,mode+"_reason":reason,
                     mode+"_flips":int((base.argmax(-1)!=after.argmax(-1)).sum())})
            row["response"]="unchecked" if ("check",k) not in r else ("ok","unsupported","outside")[int(r["check",k].argmax())]
            out["counterfactual"].append(row)


def detail(out,t,z,truth):
    p,docs,pred,verdict=z["p"],z["docs"],z["pred"],z["verdict"]
    ix=index(t,"forward")
    n=len(ix)
    votes=np.stack([vote(row,p.shape[-1]) for row in pred])
    assert len(set(z["ids"]))==n==len(truth)
    for a,name in enumerate(NAMES):
        ref=NAMES.index("regular_balanced" if name.endswith("_balanced") else "regular")
        baseline=votes[ref]
        hit=docs[a]!=""
        change=(p[a]!=p[ref]).any(axis=(0,2))
        text=np.array([bool(k) and readable(one(k)) for k in docs[a]])
        new=np.array([k in catalogue()["docs"] for k in docs[a]])
        active=np.isin(verdict[a],["raw","title","content","update","text"])
        assert (change<=active).all() and (active<=hit).all()
        assert ((votes[a]!=baseline)<=change).all()
        out["audit"].append(dict(task=t,arm=name,n=n,missing=0,read=int(hit.sum()),
             prose=int(text.sum()),structured=int((hit&~text).sum()),additional=int(new.sum()),
             no_read=int((~hit).sum()),eligible=int(active.sum()),not_used=int((hit&~active).sum()),
             unpaired=int((verdict[a]=="unpaired").sum()),unchanged=int((verdict[a]=="unchanged").sum()),
             outside=int((verdict[a]=="outside").sum()),unsupported=int((verdict[a]=="unsupported").sum()),
             change=int(change.sum()),exact_fallback=int((~change).sum()),read_no_effect=int((hit&~change).sum()),
             seed_changes=int((pred[a]!=pred[ref]).sum()),vote_changes=int((votes[a]!=baseline).sum()),
             **correct_test(votes[a]==truth,baseline==truth)))
        for j,i in enumerate(ix):
            k=docs[a,j]
            article=one(k) if k else {}
            pairs=extract(article) if k else ()
            out["reads"].append(dict(task=t,id=z["ids"][j],date=z["dates"][j],arm=name,route=z["route"][a,j],
                uid=k,source=article.get("source",""),available=article.get("ts",""),cutoff=z["times"][j],
                new=int(new[j]),text=int(text[j]),verdict=verdict[a,j],pairs=len(pairs),moving=moved(pairs),
                original=baseline[j],vote=votes[a,j],changed=int(change[j]),prior=p[ref,:,j].mean(0).tolist(),
                posterior=p[a,:,j].mean(0).tolist(),corrected=int(votes[a,j]==truth[j])-int(baseline[j]==truth[j])))
    for left,right in COMPARE:
        a,b=map(NAMES.index,(left,right))
        out["changes"].append(dict(task=t,left=left,right=right,n=n,docs=int((docs[a]!=docs[b]).sum()),
            probability=int((p[a]!=p[b]).any(axis=(0,2)).sum()),seeds=int((pred[a]!=pred[b]).sum()),
            vote=int((votes[a]!=votes[b]).sum()),**correct_test(votes[a]==truth,votes[b]==truth)))
    for j,i in enumerate(ix):
        out["matched"].append(dict(task=t,id=z["ids"][j],date=z["dates"][j],n_arms=len(NAMES),
                      **{"vote_"+name:int(votes[a,j]) for a,name in enumerate(NAMES)}))


def early_only():
    """Audit the original training lecture. No new model calls and no dependent or forward labels."""
    if PACKAGE.exists():raise RuntimeError("Use the stored diagnostic")
    out=[]
    cache_=exposure()
    scoped=screen()["both"]
    for t in scoped:
        if not any(x["source"]==METER for x in credit()[t]):continue
        z=clock(t)
        truth=dict(zip(index(t,"learn"),learning_labels(t),strict=True))
        for item in credit()[t]:
            if item["source"]!=METER:continue
            i,key=item["i"],item["key"]
            d=all_doc(key)
            data={(i,"read",k):cache_[t][i,k] for k in ("",key)}
            prior=z["p"][:,i]
            post=readout(prior,data,i,key,"accepted","read")
            np.testing.assert_array_equal(post.argmax(-1),item["up"])
            assert SPEC[t]["classes"]==["no rain","rain"]
            y=truth[i]
            b,a=[int(vote(x.argmax(-1)[:,None],2)[0]) for x in (prior,post)]
            out.append(dict(task=t,id=z["ids"][i],key=key,zero=int(d["level"][2]==0),
                 traces=int(d["level"][3]),observed_rain=int(y==1),
                 change=float((post[:,1]-prior[:,1]).mean()),adjusted=int(b!=a),
                 correct=int(a==y)-int(b==y),benefit=item["learned"]))
    print("Early measurements",len(out))
    print(Counter((x["zero"],x["observed_rain"],np.sign(x["change"])) for x in out))
    print(Counter((x["zero"],x["correct"])for x in out))
    target=PREFLIGHT.parent/"prior_measurements.csv"
    if not target.exists():table(target,out)


if __name__=="__main__":early_only()
