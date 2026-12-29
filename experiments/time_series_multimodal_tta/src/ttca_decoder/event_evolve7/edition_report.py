"""Time-matched training feedback for the edition ablation. Do not consume any held-out outcomes."""
from edition_fit import *
from scores import time_blocks
from study_config import CLOCK as CALENDAR
from scipy.stats import binomtest
import ast

MODELS=("auto",BASIC,PRIZE,ADD)
CELLS=[(m,v)for m in MODELS for v in VIEWS]
REFERENCE=ADD+"_"+EDIT
FIXED=WIRES/"second_bound.json"
SUMMARY=WIRES/"results.json"
ITEMS=("accepted","agrees","quoted","fallback","stopped","malformed","unmatched","publisher","different",
       "different_question","new_verified")
GROUPS=(*TASKS,"equal7","pooled")
LENGTHS=(8,4,16)
DRAWS=20000


def trace():
    return dict(program=sha(Path(__file__)),fit=sha(CONTRACT),terms=sha(REG),documents=sha(ISSUES),base=sha(MARK),
           questions=sha(PRODUCTION),old_training=sha(preference_file(B)),
           material={s:[sha(requests(s)),*[sha(answers(s,m))for m in JOBS]]for s in (B,ADD)},
           primary=REFERENCE,all=[m+"_"+v for m,v in CELLS],seeds=list(SEEDS),blocks=list(LENGTHS),draws=DRAWS,
           readout="Training diagnostic. Reuse original reward cache. Eligible tasks only for Brier improvement.")


def policy_name(m,b):
    return new_tag(m,b)if m in (PRIZE,ADD)else m


def bind_():
    if not FIXED.exists():
        start=monotonic()
        options=register()["eligibility"]
        banks={s:judge(s)for s in (B,ADD)}
        all_rows={}
        with expanded():
            for s in (B,ADD):
                for view in VIEWS:
                    for r in matched(s,view):
                        k=(r["id"],r["route"],view)
                        assert k not in all_rows
                        all_rows[k]=dict(r,**info(r,banks[s]))
        pending=[]
        for t,i in queries(B):
            z=data(t,B)
            uid=str(z["ids"][i])
            for m,v in CELLS:
                name=m+"_"+v
                s=ADD if m==ADD else B
                for j,seed in enumerate(SEEDS):
                    tag=policy_name(m,seed)
                    x=all_rows[uid,tag,v]
                    old=all_rows[uid,policy_name(PRIZE,seed),v]
                    original=all_rows[uid,tag,OFF]
                    for a in (x,old,original):
                        assert a["task"]==t and a["cut"]==z["times"][i]and a["end"]==z["end"][i]
                        assert a["stage"]==B and a["i"]==i
                    assert x["query"]==original["query"] and x["status"]==original["status"]
                    if v==EDIT and not x["amended"]:assert original==x
                    post=[]
                    if t in options:
                        p=z["p"][j,i]
                        post=update(p,x,banks[s]).tolist()
                        if not x["uid"]:assert post==p.tolist()
                    pending.append(dict(task=t,id=uid,i=i,seed=seed,route=tag,arm=name,policy=m,view=v,
                        article=x["uid"],checksum=x["checksum"],accepted=x["accepted"],agrees=x["agrees"],
                        quoted=x["quoted"],fallback=not x["uid"],stopped=x["status"]=="stop",
                        malformed=x["status"]=="invalid",unmatched=x["status"]=="search"and not x["uid"],
                        publisher=x["new_doc"],different=old["checksum"]!=x["checksum"],
                        different_question=old["query"]!=x["query"],new_verified=x["new_doc"]and x["accepted"],p=post))
        assert len(pending)==107*len(SEEDS)*len(CELLS)
        publish(FIXED,dict(spec=trace(),rows=pending,utc=utc(),seconds=monotonic()-start))
    z=read(FIXED)
    assert z["spec"]==trace()
    return z["rows"]


def add_rewards(rows):
    known=row_inputs(B)
    scores={};labels={}
    allowed=register()["eligibility"]
    # Use exactly the same three prior models and scoring rule as the first training replay.
    for a in known.values():
        if a["task"] not in allowed:continue
        score=np.asarray(ast.literal_eval(a["by_seed"]),float)
        assert score.shape==(len(SEEDS),)
        k=a["id"],a["uid"],a["passage"]
        if k in scores:np.testing.assert_array_equal(scores[k],score)
        else:scores[k]=score
    out=[]
    for a in rows:
        t,i=a["task"],a["i"]
        rec={k:v for k,v in a.items()if k!="p"}
        value=None
        if t in allowed:
            j=SEEDS.index(a["seed"])
            key_=a["id"],a["article"],a["checksum"]
            p=data(t,B)["p"][j,i]
            forecast=np.array(a["p"])
            assert forecast.shape==p.shape and np.isclose(forecast.sum(),1)
            prior=known.get((a["id"],a["route"]))
            if prior and a["view"]==OFF:
                assert prior["passage"]==a["checksum"]
                value=float(ast.literal_eval(prior["by_seed"])[j])
            elif key_ in scores:value=float(scores[key_][j])
            else:
                if t not in labels:labels[t]=raw(t,B)
                value=float(one_reward(p,forecast,labels[t][i]))
            if not a["article"]:assert value==0.
        else:assert a["p"]==[]
        out.append(dict(rec,value=value))
    return out


def tensors(rows,allowed):
    observed={(r["task"],r["i"],r["arm"],r["seed"]):r for r in rows}
    assert len(observed)==len(rows)
    z={}
    for t in TASKS:
        for policy,v in CELLS:
            name=policy+"_"+v
            n=len(phases(t,B))
            fields=(*ITEMS,"value")if t in allowed else ITEMS
            z[t,name]={k:np.array([[observed[t,i,name,b][k]for b in SEEDS]for i in range(n)],float)for k in fields}
            a=z[t,name]
            assert all(np.isfinite(q).all()for q in a.values())
            assert (a["fallback"]==a["stopped"]+a["malformed"]+a["unmatched"]).all()
            if policy in (BASIC,"auto"):assert np.ptp(a["accepted"],axis=1).max()==0
    return z


def subset(t):return [t]if t in TASKS else TASKS


def average(a,t):
    if t=="pooled":return np.concatenate(list(a.values())).mean(0)
    return np.mean([a[k].mean(0)for k in subset(t)],axis=0)


def metrics(z,eligible):
    result=[]
    for policy,v in CELLS:
        name=policy+"_"+v
        for t in GROUPS:
            report=dict(task=t,arm=name,n=sum(len(z[u,name]["accepted"])for u in subset(t)))
            for key_ in (*ITEMS,"value"):
                if key_=="value"and t not in eligible:
                    report[key_]=report[key_+"_sd"]=None
                    continue
                data_={u:z[u,name][key_]for u in subset(t)}
                total=average(data_,t)
                report[key_]=float(total.mean())
                report[key_+"_sd"]=float(total.std(ddof=1))
            result.append(report)
    return result


def tests(z,eligible,reps=DRAWS):
    dates={t:data(t,B)["dates"].tolist()for t in TASKS}
    pairs=[(REFERENCE,m+"_"+v) for m,v in CELLS if m+"_"+v!=REFERENCE]
    pairs.extend((m+"_"+EDIT,m+"_"+OFF)for m in ("auto",BASIC,PRIZE))
    result=[]
    for block in LENGTHS:
        w=time_blocks(dates,CALENDAR,block,reps)
        for left,right in pairs:
            for key_,targets in (("accepted",GROUPS),("value",eligible)):
                delta={t:z[t,left][key_]-z[t,right][key_]for t in TASKS if (t in eligible or key_=="accepted")}
                draws={t:w[t]@a.mean(1)for t,a in delta.items()}
                for t in targets:
                    units=subset(t)
                    denom=sum(len(delta[k])for k in units)
                    if t=="pooled":sample=sum(draws.values())/denom
                    else:sample=np.mean([draws[u]/len(delta[u])for u in units],axis=0)
                    dif=average(delta,t)
                    np.testing.assert_allclose(dif.mean(),sample[0],atol=1.e-12)
                    low,high=np.quantile(sample[1:],[.025,.975])
                    row=dict(task=t,n=denom,metric=key_,block=block,arm=left,control=right,
                            gain=float(sample[0]),sd=float(dif.std(ddof=1)),low=float(low),high=float(high))
                    for j,b in enumerate((*SEEDS,"majority")):
                        success=harm=prob=None
                        if key_=="accepted":
                            a,c=(np.concatenate([z[u,k][key_]for u in units])for k in (left,right))
                            diff=(a.sum(1)>=2).astype(int)-(c.sum(1)>=2).astype(int)if b=="majority"else a[:,j]-c[:,j]
                            success=int((diff>0).sum());harm=int((diff<0).sum())
                            prob=float(binomtest(success,success+harm,p=.5).pvalue)if success+harm else 1.
                        row.update({f"gain_{b}":success,f"loss_{b}":harm,f"p_{b}":prob})
                    result.append(row)
    return result


def synthetic():
    rng=np.random.default_rng(SEED)
    z={}
    allowed=TASKS[:1]
    for t in TASKS:
        for m,v in CELLS:
            x={k:np.zeros((len(phases(t,B)),len(SEEDS)))for k in ITEMS}
            x["accepted"]=(rng.random(x["accepted"].shape)>.5).astype(float)
            if t in allowed:x["value"]=x["accepted"]*.01
            z[t,m+"_"+v]=x
    m=metrics(z,allowed)
    g=tests(z,allowed,32)
    assert len(m)==len(GROUPS)*len(CELLS)
    assert all(x["task"]in allowed or x["value"]is None for x in m)
    assert all(x["metric"]=="accepted" or x["p_majority"]is None for x in g)
    assert not any(x["metric"]=="value" and x["task"]not in allowed for x in g)
    return len(m),len(g)


def report(verify=False):
    assert FIXED.exists() and read(FIXED)["spec"]==trace()
    if verify:assert SUMMARY.exists()
    if not SUMMARY.exists():
        t0=monotonic()
        allowed=register()["eligibility"]
        rows=add_rewards(bind_())
        z=tensors(rows,allowed)
        results=dict(metrics=metrics(z,allowed),paired=tests(z,allowed),by_origin=rows)
        files={k:table(WIRES/(k+".csv"),v)for k,v in results.items()}
        publish(SUMMARY,dict(inputs=sha(FIXED),files=files,utc=utc(),seconds=monotonic()-t0,
           caution="Training only. Same-position majority test for verified answers is descriptive and "
                   "unweighted across origins. No significance claim. No Brier feedback from negative controls."))
    item=read(SUMMARY)
    assert item["inputs"]==sha(FIXED)
    for k,v in item["files"].items():assert sha(WIRES/(k+".csv"))==v
    return item["utc"]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("dry","freeze","report","verify"))
    args=p.parse_args()
    with enter("summary"):
        if args.mode=="dry":print(synthetic())
        elif args.mode=="freeze":print(len(bind_()))
        else:print(report(args.mode=="verify"))
