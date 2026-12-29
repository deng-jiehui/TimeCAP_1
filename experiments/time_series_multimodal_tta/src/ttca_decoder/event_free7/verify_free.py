"""Check signed outputs and count mechanisms, using saved forecasts/metrics only."""
from collections import Counter
import csv
import re
import os
import json
import sqlite3
import numpy as np
from free_config import ARCH,INDEX,OUT,PREFLIGHT,FREEZE,SCORE,LOCK,TASKS,HOURS,HISTORY,sha,read,publish,utc
from opening import DIR,context,parse,first_prompt
from inference import Model
from inputs import LIMIT,clean
from baseline import load
from make_index import load_pool,masked
from archive_search import ARMS,PRIMARY,PAIRS,follow_prompt,Catalog,words
from execute_free import STAGE,verify,check_task
from forecast_free import checked,CALIB,VARIANTS
from check_free import verify_lock,untouched
from evaluate_free import verify_score
from scores import table
from origin7_zones import PILS

DEST=OUT/"analysis"
DONE=DEST/"complete.json"
DATE=r"\b(?:[0-9]+|January|February|March|April|May|June|July|August|September|October|November|December)\b"


def rows(file):
    with file.open(encoding="utf-8-sig") as s:
        return list(csv.DictReader(s))


def counts(seq):
    return dict(Counter(seq))


def cache(path):
    with sqlite3.connect(f"file:{path}?mode=ro",uri=True) as conn:
        results={k:(json.loads(raw),length,n) for k,raw,length,n in
                 conn.execute("SELECT key,result,tokens,generated FROM replies WHERE mode=0")}
    assert all(0<=q[-1]<=LIMIT for q in results.values())
    return results


def normalize(q):
    return " ".join(re.sub(DATE,"",q.lower(),flags=re.I).split())


def expansion(docs):
    original=HISTORY/"index/docs.json"
    assert sha(original)==read(ARCH/"institutional.json")["public_index"]
    prior={d["uid"]:d for d in read(original)}
    output=[]
    for kind in sorted(set(d["evidence"] for d in docs)):
        selected=[d for d in docs if d["evidence"]==kind]
        matched=[d for d in selected if d["uid"] in prior]
        before=[len(prior[d["uid"]]["text"].split()) for d in matched]
        now=[len(d["body"].split()) for d in matched]
        output.append(dict(source=kind,available=len(selected),matched=len(before),
                           previous_median=np.median(before) if before else "",
                           current_median=np.median(now) if now else "",
                           longer=sum(a>b for a,b in zip(now,before,strict=True)),previous_words=sum(before),
                           current_words=sum(now),total_words=sum(len(d["body"].split()) for d in selected)))
    return output


def decode_cost(observations):
    result=[]
    for phase in ("cal","review","all"):
        for condition in ("initial","agent","blind"):
            data=[z for z in observations if (phase=="all" or z[0]==phase) and z[1]==condition]
            if not data:
                continue
            result.append(dict(phase=phase,condition=condition,n=len(data),inputs=sum(q[2] for q in data),
                      outputs=sum(q[3] for q in data),limit_hits=sum(q[3]==LIMIT for q in data),
                      multiline=sum("\n" in q[4] for q in data),
                      includes_year=sum(bool(re.search(r"\b20[01]\d\b|\b2020\b",q[4])) for q in data),
                      invalid=sum(q[5]=="invalid" for q in data),stop=sum(q[5]=="stop" for q in data)))
    return result


def coverage(cat,trace,hits):
    # Descriptive lexical check only, never a comparison between two newly scored retrieval models.
    result=[]
    for phase in ("cal","review"):
        for t in (*TASKS,"all"):
            selected={r["id"]:r for r in trace if r["phase"]==phase and (r["task"]==t or t=="all")}
            opened=[r for r in hits if r["id"] in selected and r["arm"]=="agent"]
            after=visible=retained=0
            for r in opened:
                query=selected[r["id"]]["first" if r["slot"]==1 else "next"]
                terms={w for w in words(normalize(query)) if len(w)>=4}
                doc=cat.docs[r["index"]]
                parts=doc["body"].split()
                lead=set(words(doc["title"]+" "+" ".join(parts[:148])))
                extra=(terms-lead)&set(cat.bags[r["index"]])
                window=set(words(" ".join(parts[r["offset"]:r["offset"]+r["words"]])))
                after+=int(bool(extra))
                retained+=int(bool(window&extra))
                visible+=int(bool(window&terms))
            rows_here=list(selected.values())
            result.append(dict(task=t,phase=phase,n=len(selected),first_forms=len(set(r["first"].lower() for r in rows_here)),
                    undated=len(set(normalize(r["first"]) for r in rows_here)),first_different=sum(r["first_diff"] for r in rows_here),
                    different_set=sum(r["both_differ"] for r in rows_here),stopped=sum(r["action"]=="stop" for r in rows_here),
                    continued=sum(r["action"]=="search" for r in rows_here),opened=len(opened),
                    periodic=sum(r["periodic"] for r in opened),whole=sum(r["words"]==r["size"] for r in opened),
                    later_window=sum(r["offset"]>0 for r in opened),keyword_in_passage=visible,
                    new_keyword_beyond_148=after,retained_keyword_beyond_148=retained))
    return result


def check_search(cat):
    open_cache=cache(DIR/"first.sqlite")
    follow_cache={k:v for f in STAGE.glob("follow*.sqlite") for k,v in cache(f).items()}
    trace=[]
    generations=[]
    metadata=[]
    hits=[]
    for t in TASKS:
        z=load(t)
        first=read(DIR/(t+".json"))["rows"]
        obj=check_task(t)
        for i,(a,r) in enumerate(zip(first,obj["rows"],strict=True)):
            assert r["id"]==a["id"]==z["ids"][i] and r["phase"]==z["phase"][i]
            assert r["query"]==a["query"] and r["first_parse"]==a["status"]
            state=context(t,z,i)
            assert Model.key(first_prompt(state),0)==a["cache"]
            assert open_cache[a["cache"]][0]==a["raw"] and parse(a["raw"])==(a["status"],a["query"])
            generations.append((r["phase"],"initial",*open_cache[a["cache"]][1:],a["raw"],a["status"]))
            route=r["arms"]
            agent=route["agent"]
            assert route["first"][0]==route["fixed_follow"][0]==route["blind"][0]==agent[0]
            assert route["headlines"]==agent and sum(d>=0 for d in agent)==sum(d>=0 for d in route["auto_equal"])
            assert all(not cat.docs[d]["periodic"] for x in ("event_auto","event_first","no_periodic","auto_no_periodic")
                       for d in route[x] if d>=0)
            row=dict(id=r["id"],first=agent[0],summary=clean(str(z["summary"][i])),support=r["support"],
                     query=r["query"],state=state)
            for which in ("agent","blind"):
                reply=r["follow"][which]
                p=follow_prompt(t,row,cat,which=="blind")
                if p is None:
                    assert reply["status"]=="no_candidate" and reply["cache"] is None
                else:
                    assert reply["cache"]==Model.key(p,0) and follow_cache[reply["cache"]][0]==reply["raw"]
                    assert parse(reply["raw"],True)==(reply["status"],reply["query"])
                    generations.append((r["phase"],which,*follow_cache[reply["cache"]][1:],reply["raw"],reply["status"]))
            a2=r["follow"]["agent"]
            b2=r["follow"]["blind"]
            trace.append(dict(task=t,id=r["id"],phase=r["phase"],cutoff=int(z["times"][i]),
                     support=r["support"],first=r["query"],initial=r["first_parse"],
                     next=a2["query"],action=a2["status"],blind=b2["query"],blind_action=b2["status"],
                     first_hit=agent[0],second_hit=agent[1],auto_lead=route["auto"][0],
                     first_diff=int(agent[0]!=route["auto"][0]),other_query=int(a2["query"]!=b2["query"]),
                     second_diff=int(agent[1]!=route["blind"][1]),both_differ=int(sorted(agent)!=sorted(route["auto_equal"])),
                     after_body=int(agent[1]!=route["fixed_follow"][1] and agent[1]>=0)))
            for name in ARMS:
                for j,d in enumerate(route[name]):
                    if d<0:
                        continue
                    article=cat.docs[d]
                    meta=r["readings"][("headline:" if name=="headlines" else "full:")+str(d)]
                    age=(int(z["times"][i])-article["ts"])/3600
                    assert 0<age<=HOURS and d in cat.views[r["id"]]["eligible"]
                    assert meta["uid"]==article["uid"] and meta["words"]<=meta["total"]
                    hits.append(dict(task=t,id=r["id"],phase=r["phase"],arm=name,slot=j+1,index=d,
                         stream=article["stream"],issuer=article["issuer"],hours=age,periodic=article["periodic"],
                         words=meta["words"],offset=meta["offset"],size=meta["total"]))
        metadata.append(dict(task=t,n=obj["n"],reader=obj["reader"]["requests"],tokens=obj["reader"]["tokens"],
                             seconds=obj["seconds"],read_seconds=obj["read_seconds"]))
    assert len(trace)==757 and len(set(q["id"] for q in trace))==757
    for phase in ("cal","review","all"):
        subset=[r for r in trace if phase=="all" or r["phase"]==phase]
        x=[r for r in hits if phase=="all" or r["phase"]==phase]
        real=[r for r in x if r["arm"]=="agent"]
        yield phase,dict(n=len(subset),first_distinct=len(set(r["first"].casefold() for r in subset)),
            undated=len(set(normalize(r["first"]) for r in subset)),
            new_follow_terms=len(set(normalize(r["next"]) for r in subset if r["action"]=="search")),
            first_parse=counts(r["initial"] for r in subset),actions=counts(r["action"] for r in subset),
            blind_actions=counts(r["blind_action"] for r in subset),
            repeated=sum(r["action"]=="search" and normalize(r["first"])==normalize(r["next"]) for r in subset),
            first_different=sum(r["first_diff"] for r in subset),sets_different=sum(r["both_differ"] for r in subset),
            body_changed_query=sum(r["other_query"] for r in subset),
            body_changed_second=sum(r["second_diff"] for r in subset),
            new_vs_fixed_second=sum(r["after_body"] for r in subset),
            reads=counts(r["arm"] for r in x),agent_streams=counts(r["stream"] for r in real),
            whole=sum(r["words"]==r["size"] for r in real),later_window=sum(r["offset"]>0 for r in real))
    yield "files",{"queries.csv":table(DEST/"queries.csv",trace),"reads.csv":table(DEST/"reads.csv",hits),
                   "expansion.csv":table(DEST/"expansion.csv",expansion(cat.docs)),
                   "decode.csv":table(DEST/"decode.csv",decode_cost(generations)),
                   "coverage.csv":table(DEST/"coverage.csv",coverage(cat,trace,hits)),
                   "cost.csv":table(DEST/"cost.csv",metadata)}


def verify_metrics():
    m=rows(SCORE.parent/"metrics.csv")
    p=rows(SCORE.parent/"paired.csv")
    audit=rows(SCORE.parent/"audit.csv")
    changes=rows(SCORE.parent/"changes.csv")
    summary=[]
    for v in VARIANTS:
        for name in ARMS:
            group=[x for x in m if x["variant"]==v and x["arm"]==name]
            all7=next(x for x in group if x["task"]=="equal7")
            detail=[x for x in group if x["task"] in TASKS]
            assert len(detail)==7 and sum(int(x["n"]) for x in detail)==382
            for key in ("f1","ba","kappa","auroc","accuracy","brier"):
                if any(x[key]=="" for x in detail):
                    assert all7[key]==""
                else:
                    np.testing.assert_allclose(float(all7[key]),np.mean([float(x[key]) for x in detail]),atol=1.e-10)
            desc=[r for r in audit if r["variant"]==v and r["arm"]==name]
            fields=("n","read","read_second","no_read","adopted","abstained","tie","past_only","redundant",
                    "changed","exact_fallback","vote_changes","fixes","harms")
            sums={k:sum(int(x[k]) for x in desc) for k in fields}
            assert sums["exact_fallback"]+sums["changed"]==sums["n"]==382
            assert sum(sums[k] for k in ("adopted","abstained","tie","past_only","redundant"))==sums["read"]
            summary.append(dict(variant=v,arm=name,**sums,**{k:all7[k] for k in ("f1","f1_sd","ba","kappa","auroc","brier")}))
    contrast=[]
    for (left,right) in PAIRS:
        selected=[r for r in changes if r["variant"]=="fixed" and r["left"]==left and r["right"]==right]
        sums={k:sum(int(r[k]) for r in selected) for k in ("n","other_set","new_documents","unique_used",
              "changed_probability","changed_seed_votes","changed_votes","fixes","harms")}
        a=next(r for r in p if r["task"]=="equal7" and r["block"]=="8" and r["variant"]=="fixed"
               and r["left"]==left and r["right"]==right)
        assert sums["n"]==382 and int(a["fixes"])==sums["fixes"] and int(a["harms"])==sums["harms"]
        f=[float(next(r["f1"] for r in summary if r["arm"]==x and r["variant"]=="fixed")) for x in (left,right)]
        np.testing.assert_allclose(f[0]-f[1],float(a["f1"]),atol=1e-10)
        contrast.append(dict(left=left,right=right,**sums,**{k:a[k] for k in ("f1","f1_lo","f1_hi",
                "f1_adjusted_lo","f1_adjusted_hi","mcnemar_p","mcnemar_adjusted","auroc","ba","kappa","brier")}))
    return {"summary.csv":table(DEST/"summary.csv",summary),"contrasts.csv":table(DEST/"contrasts.csv",contrast)}


def provenance(docs):
    # Post-freeze description only. A different regional issuing office is a proxy, not proof of irrelevance.
    groups={}
    for r in rows(SCORE.parent/"articles.csv"):
        doc=docs[int(r["index"])]
        assert doc["uid"]==r["doc"]
        source=doc["stream"]
        region="unassessed"
        if r["task"] in PILS and source in ("NOW","HWO","LSR","discussion"):
            site=PILS[r["task"]][0][-3:]
            region="same_office" if doc["issuer"].endswith(site) else "other_office"
        fields=(r["task"],r["arm"],r["slot"],source,region)
        count=groups.setdefault(fields,Counter())
        count["read"]+=1
        count[r["reason"]]+=1
    return [dict(task=t,arm=name,slot=step,stream=kind,office=where,n=c["read"],used=c["admit"],
                 rejected=c["no_evidence"],tied=c["tie"],past_only=c["past_only"],duplicate=c["weaker_repeat"])
            for (t,name,step,kind,where),c in sorted(groups.items())]


def verify_all():
    verify_lock()
    verify()
    checked()
    verify_score()
    if DONE.exists():
        d=read(DONE)
        assert d["assessment"]==sha(SCORE)
        for name,sig in d["files"].items():
            assert sha(DEST/name)==sig
        return d
    docs,views=load_pool()
    rebuilt,coverage=masked(docs)
    assert rebuilt==views and coverage==read(INDEX)["coverage"]
    cat=Catalog(docs,views,{})
    main=dict(check_search(cat))
    info=rows(ARCH/"institutional_status.csv")
    origins=Counter()
    for d in info:
        origins[d["issuer"],d["status"]=="verified"]+=1
    summary=[dict(issuer=s,requested=origins[s,True]+origins[s,False],verified=origins[s,True],
              excluded=origins[s,False]) for s in sorted(set(r["issuer"] for r in info))]
    files=main.pop("files")
    files.update(verify_metrics())
    files["provenance.csv"]=table(DEST/"provenance.csv",provenance(docs))
    files["recovery.csv"]=table(DEST/"recovery.csv",summary)
    note=dict(prior=untouched(),assessment=sha(SCORE),files=files,search=main,
              institution_status=counts(d["status"] for d in info),utc=utc())
    publish(DONE,note)
    return note


if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    print(json.dumps(verify_all()["search"]["review"],ensure_ascii=False))
