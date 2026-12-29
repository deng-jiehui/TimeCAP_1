"""How much of a news strategy's performance is lost before it retrieves a document? No labels or inference."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import csv
import numpy as np
from shared_report import (NEUTRAL,CONTRACT_,SENT,STUDY,AUTHORS,RAW,SHAM,COMMON,BASIC,SEEDS,
    er,REPORT_,PREVIEW_,contract_common,report_shared,locked_task,TASKS,B,SEED,data,phases,sha,read,publish,utc,table)
from scores import correct_test

AREA=NEUTRAL/"fallback"
PLAN_F=AREA/"design.json"
DONE_F=AREA/"report.json"
WRITERS=tuple(k for k in AUTHORS if k!="auto")
OBS=("accepted","fallback","rescued","malformed","stopped","automatic_only","agent_only",
     "same_article","same_reading","different_source","same_verdict","both_verified")
ORDINARY="assigned"
RESCUED="retry"
MODE=(ORDINARY,RESCUED)


def design(create=False):
    proto=contract_common()
    spec=dict(registered=sha(CONTRACT_),queries=sha(STUDY),source=sha(Path(__file__)),
         authors=list(AUTHORS),monitored=proto["permitted"],seeds=list(SEEDS),matching=list(OBS),modes=list(MODE),
         blocks=list(er.LENGTHS),resamples=er.DRAWS,source_files=["outcomes.csv","second/matched.json"],
         plan="After an invalid generation, issue the ordinary automatic request instead of doing nothing. "
          "This decision uses the syntax only, before any retrieval or check. Do not replace a stop or an "
          "unsuccessful search. No second retrieval, no change in the one-article budget. Use the exact automatic "
          "row for that same training task, time and seed. Never substitute on a failed citation. Report separate "
          "paired contributions relative to untouched assignment and automatic, all origins. Use the same common "
          "forecast question for all arms. Include the full applied half-Brier reduction and the reduction when "
          "requiring a verified common answer for both strategies. The latter is zero on verification failure. "
          "Never read a target, fit any parameters, or infer that the gate improves classification. "
          "Only the previously assessed training returns are reused; no test access or policy selection.")
    if not PLAN_F.exists():
        assert create and not SENT.exists()and not PREVIEW_.exists()
        AREA.mkdir(exist_ok=True,parents=True)
        publish(PLAN_F,dict(spec=spec,utc=utc()))
    assert read(PLAN_F)["spec"]==spec
    return spec


def effective(active,automatic,rescue):
    if rescue and active["malformed"]:
        assert active["fallback"]and not (active["stopped"]or active["unmatched"]or active["article"])
        return automatic
    return active


def facts(r,a):
    present=bool(r["article"]and a["article"])
    return dict(automatic_only=a["accepted"]and not r["accepted"],agent_only=r["accepted"]and not a["accepted"],
      both_verified=bool(a["accepted"]and r["accepted"]),same_verdict=a["accepted"]==r["accepted"],
      same_article=present and a["article"]==r["article"],
      same_reading=present and (r["article"],r["passage"])==(a["article"],a["passage"]),
      different_source=present and a["source"]!=r["source"])


def treatment(actor,auto,method,retry):
    chosen=effective(actor,auto,retry)
    r=chosen
    paired=facts(r,auto)
    assert not paired["same_reading"]or paired["same_verdict"]
    assert not paired["different_source"]or not paired["same_article"]
    gain=r["value"]
    rv=dict(task=r["task"],i=r["i"],id=r["id"],seed=r["seed"],arm=method,
        mode=RESCUED if retry else ORDINARY,source=r["source"],article=r["article"],passage=r["passage"],
        accepted=r["accepted"],fallback=r["fallback"],
        rescued=bool(retry and actor["malformed"]),malformed=actor["malformed"],stopped=actor["stopped"],
        value=gain,gated=gain if gain is None or r["accepted"]else 0.,**paired)
    return rv

def lines():
    from shared_reader import ASSIGNMENT,plan_shared
    report_shared(True)
    signed=read(REPORT_)
    path=NEUTRAL/"outcomes.csv"
    assert sha(path)==signed["files"]["outcomes"]
    assert sha(ASSIGNMENT)==read(PREVIEW_)["spec"]["plan"]
    matches={(x["id"],x["route"]):x for x in plan_shared()["records"]}
    labels=set(design()["monitored"])
    raw_={}
    with path.open()as f:
        for r in csv.DictReader(f):
            for k in ("accepted","own","fallback","stopped","malformed","unmatched"):
                assert r[k]in ("True","False")
                r[k]=r[k]=="True"
            for k in ("seed","i"):r[k]=int(r[k])
            tag=r["arm"]if r["arm"]in ("auto",BASIC)else r["arm"]+"_"+str(r["seed"])
            x=matches[r["id"],tag]
            assert x["uid"]==r["article"]and x["checksum"]==r["passage"]
            assert (x["status"]=="invalid")==r["malformed"]and (x["status"]=="stop")==r["stopped"]
            assert bool(x["uid"])!=r["fallback"]
            r["source"]=x["source"]
            r["value"]=float(r["value"])if r["value"]else None
            assert (r["task"]in labels)==(r["value"]is not None)
            raw_[r["id"],r["seed"],r["arm"]]=r
    panel=[]
    assert len(raw_)==107*len(SEEDS)*len(AUTHORS)
    for (uid,b,g),r in raw_.items():
        a=raw_[uid,b,"auto"]
        assert a["i"]==r["i"]and a["task"]==r["task"]and not a["malformed"]
        for retry in ([False,True]if g in WRITERS else [False]):panel.append(treatment(r,a,g,retry))
    return panel


def units():
    return [("auto",ORDINARY)]+[(k,v)for k in WRITERS for v in MODE]


def comparisons():
    for g in WRITERS:
        yield (g,RESCUED),(g,ORDINARY)
        yield (g,RESCUED),("auto",ORDINARY)
    yield (COMMON,RESCUED),(RAW,RESCUED)
    yield (COMMON,RESCUED),(SHAM,RESCUED)


def tabulate(rows,allowed):
    index={(x["task"],x["arm"],x["mode"],x["seed"],x["i"]):x for x in rows}
    assert len(index)==len(rows)
    output={}
    for t in TASKS:
        keys=(*OBS,"value","gated")if t in allowed else OBS
        n=len(phases(t,B))
        for g,v in units():
            a={k:np.array([[index[t,g,v,b,i][k]for b in SEEDS]for i in range(n)],float)for k in keys}
            assert all(np.isfinite(q).all()for q in a.values())
            assert np.array_equal(a["accepted"],a["agent_only"]+a["both_verified"])
            assert np.array_equal(a["same_verdict"],1.-a["agent_only"]-a["automatic_only"])
            if v==RESCUED:
                assert np.array_equal(a["rescued"],a["malformed"])
                keep=a["rescued"]==0
                for key in keys:
                    assert np.array_equal(a[key][keep],output[t,(g,ORDINARY)][key][keep])
                for key in ("accepted","fallback","value","gated"):
                    if key in keys:assert np.array_equal(a[key][~keep],output[t,("auto",ORDINARY)][key][~keep])
            output[t,(g,v)]=a
    return output

def summarize_(rows,allowed,reps):
    z=tabulate(rows,allowed)
    main=[];contrasts=[]
    for t in er.GROUPS:
        groups=er.subset(t)
        for arm in units():
            line=dict(task=t,n=sum(len(phases(u,B))for u in groups),arm=arm[0],mode=arm[1])
            for metric in (*OBS,"value","gated"):
                if metric not in OBS and t not in allowed:line[metric]=line[metric+"_sd"]=None;continue
                vals=er.average({k:z[k,arm][metric]for k in groups},t)
                line[metric]=float(vals.mean())
                line[metric+"_sd"]=float(vals.std(ddof=1))
            main.append(line)
    dates={t:data(t,B)["dates"].tolist()for t in TASKS}
    for width in er.LENGTHS:
        draws=er.time_blocks(dates,er.CALENDAR,width,reps)
        for left,right in comparisons():
            for metric,tasks in (("accepted",er.GROUPS),("value",allowed),("gated",allowed)):
                delta={u:z[u,left][metric]-z[u,right][metric]for u in TASKS if metric in OBS or u in allowed}
                boot={u:draws[u]@v.mean(1)for u,v in delta.items()}
                for t in tasks:
                    group=er.subset(t)
                    n=sum(len(delta[u])for u in group)
                    v=er.average(delta,t)
                    if t=="pooled":b=sum(boot.values())/n
                    else:b=np.mean([boot[u]/len(delta[u])for u in group],axis=0)
                    np.testing.assert_allclose(b[0],v.mean(),atol=1.e-12)
                    lo,hi=np.quantile(b[1:],[.025,.975])
                    test=dict(fixes=None,harms=None,mcnemar_p=None)
                    if metric=="accepted":
                        def accepted(s):return np.concatenate([z[u,s][metric]for u in group]).sum(1)>=2
                        test=correct_test(accepted(left),accepted(right))
                    contrasts.append(dict(task=t,n=n,metric=metric,block=width,arm=left[0],mode=left[1],
                        reference=right[0],control=right[1],gain=float(v.mean()),sd=float(v.std(ddof=1)),
                        low=float(lo),high=float(hi),**test))
    return main,contrasts

def demo():
    output=[]
    for t in TASKS:
        for i in range(len(phases(t,B))):
            for b in SEEDS:
                plain=dict(task=t,id=t+str(i),i=i,seed=b,value=.01 if t==TASKS[0]else None,
                  article="news",passage="p",source="s",accepted=True,own=True,fallback=False,
                  stopped=False,malformed=False,unmatched=False)
                decline=dict(plain,article="",passage="",source="",fallback=True,accepted=False,
                             value=0. if t==TASKS[0]else None,own=False)
                cases={"auto":plain,COMMON:dict(decline,malformed=True),SHAM:dict(decline,stopped=True),
                    BASIC:dict(decline,unmatched=True),RAW:dict(plain,source="other",article="doc",accepted=False)}
                for name,mode in units():
                    output.append(treatment(cases[name],plain,name,mode==RESCUED))
    m,p=summarize_(output,TASKS[:1],32)
    results={x["arm"]:x for x in m if x["task"]=="equal7"and x["mode"]==RESCUED}
    assert results[COMMON]["accepted"]==1. and all(results[a]["accepted"]==0. for a in (SHAM,RAW,BASIC))
    assert results[RAW]["different_source"]==1.
    assert all(not r["rescued"]for r in output if r["arm"]!=COMMON)
    return len(m),len(p)

def analyze(verify=False):
    spec=design()
    if verify:assert DONE_F.exists()
    data_=dict(plan=sha(PLAN_F),source=sha(REPORT_))
    if not DONE_F.exists():
        start=monotonic()
        rows=lines()
        m,p=summarize_(rows,spec["monitored"],er.DRAWS)
        outputs={k:table(AREA/(k+".csv"),v)for k,v in dict(metrics=m,paired=p,outcomes=rows).items()}
        publish(DONE_F,dict(spec=data_,files=outputs,utc=utc(),seconds=monotonic()-start,labels=False))
    item=read(DONE_F)
    assert item["spec"]==data_
    for k,v in item["files"].items():assert sha(AREA/(k+".csv"))==v
    return item["utc"]


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("op",choices=("test","register","report","verify"))
    mode=cli.parse_args().op
    with locked_task("syntactic_fallback"):
        if mode=="test":print(demo())
        elif mode=="register":
            demo()
            print(design(True)["authors"])
        else:print(analyze(mode=="verify"))
