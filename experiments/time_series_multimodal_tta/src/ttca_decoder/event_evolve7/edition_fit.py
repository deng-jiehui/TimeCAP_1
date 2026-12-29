"""Recompute first-stage supervision under edited issues; fit only the changed policy, never the reader."""
from edition_replay import *
import retrieval_train as rt
import csv

REWARD=WIRES/"first_credit.json"
CONTRACT=WIRES/"training.json"
PRODUCTION=WIRES/"questions.json"


def row_inputs(stage):
    note=read(preference_file(stage))
    source=preference_file(stage).parent/"assignments.csv"
    assert sha(source)==note["report"] and sha(rawfile(stage))==note["info"]["binding"]
    with source.open()as f:rows=list(csv.DictReader(f))
    return {(r["id"],r["route"]):r for r in rows}


def credits():
    known=row_inputs(A)
    original={(r["id"],r["route"]):r for r in confirm(A)["rows"]}
    wanted=register()["eligibility"]
    bank=judge(A)
    rows=[];truth={}
    with expanded():
        for r in matched(A,EDIT):
            tag=r["id"],r["route"]
            x=known[tag];old=original[tag]
            u=info(r,bank)
            t,i=r["task"],r["i"]
            changed=(r["uid"],r["checksum"])!=(old["uid"],old["checksum"])
            if not changed:
                assert (x["accepted"]=="True")==u["accepted"] and float(x["relevance"])==u["relevance"]
                value=float(x["impact"])if x["impact"] else None
            elif t in wanted:
                if t not in truth:truth[t]=raw(t,A)
                p=data(t,A)["p"][:,i]
                value=float(np.mean(one_reward(p,update(p,r,bank),truth[t][i])))
            else:value=None
            assert (value is not None)==(t in wanted)
            rows.append(dict(r,**u,passage=r["checksum"],impact=value,raw=x["raw"],different=changed))
    return rows


def rebuild(base,updated):
    available={(v["id"],v["objective"]):v for v in updated}
    assert len(available)==len(updated)
    result=[];summary=[]
    for p in base:
        key=p["id"],p["objective"]
        now=available.get(key,p)
        assert all(now[k]==p[k]for k in ("i","task","stage","objective","id"))
        assert now["first"]!=now["second"] and now["preferred"]!=now["rejected"]
        result.append(now)
        summary.append(dict(id=p["id"],task=p["task"],objective=p["objective"],retained=key not in available,
           old=p["positive"],current=now["positive"],prior_rejected=p["negative"],new_rejected=now["negative"],
           document=p["first"]!=now["first"],winner=p["preferred"]!=now["preferred"],
           supervision=any(p[z]!=now[z]for z in ("preferred","rejected"))))
    return result,summary


@lru_cache(maxsize=1)
def decide():
    spec=dict(program=sha(Path(__file__)),terms=sha(REG),index=sha(marker("wire")),data=sha(requests(A)),
           judge=[sha(answers(A,m)) for m in JOBS],baseline=sha(preference_file(A)))
    if not REWARD.exists():
        start=monotonic()
        base=pair_for(A,PRIZE,SEEDS[0])
        rows=credits()
        updated=contrasts(A,rows)["ordinary"]
        pairs,entries=rebuild(base,updated)
        differences={r["id"]for r in rows if r["different"]}
        assert all(not r["supervision"]or r["id"]in differences for r in entries)
        assert len(pairs)==len(base) and all(pair_for(A,PRIZE,b)==base for b in SEEDS)
        audit=table(WIRES/"differences.csv",entries)
        counts=dict(n=len(pairs),available=len(updated),revised_origins=len(differences),
            changed=sum(v["supervision"]for v in entries),winner=sum(v["winner"]for v in entries),
            retained=sum(v["retained"]for v in entries),objectives=dict(Counter(v["objective"]for v in pairs)))
        publish(REWARD,dict(spec=spec,inputs=digest(rows),audit=audit,pairs=pairs,counts=counts,
                            seconds=monotonic()-start,utc=utc()))
    v=read(REWARD)
    assert v["spec"]==spec and v["audit"]==sha(WIRES/"differences.csv")
    return v


def derive(pairs):
    jobs,groups=training_set(A)
    base=pair_for(A,PRIZE,SEEDS[0])
    original,order=groups[PRIZE,SEEDS[0]]
    assert all(groups[PRIZE,k]==(original,order)for k in SEEDS)
    new={};design=[]
    for j,(p,x)in enumerate(zip(base,pairs,strict=True)):
        q=prompt(p["task"],A,p["i"])
        assert [digest([q,p[side]])for side in ("preferred","rejected")]==original[j]
        assert p["objective"]==x["objective"]==order[j]
        both=[]
        for name in ("preferred","rejected"):
            h=digest([q,x[name]])
            both.append(h)
            if h not in jobs:new[h]=q,x[name]
        design.append(both)
    return jobs,new,original,design,order


def path_for(b):
    return WIRES/f"refit_r{RANK}_lr2e4_b{BATCH}_s{b}.pt"


def setup(_):return dict(source=feature_key(A),new=sha(REWARD))


@lru_cache(maxsize=1)
def verify_weights():
    saved=read(CONTRACT)
    assert saved["credit"]==sha(REWARD) and saved["original"]==sha(weights_ready(A))
    assert saved["program"]==sha(Path(__file__)) and saved["inputs"]==sha(REG)
    assert saved["reuse"]==(not decide()["counts"]["changed"])
    result={}
    for seed in SEEDS:
        path=checkpoint(A,PRIZE,seed) if saved["reuse"]else path_for(seed)
        mark=path.with_suffix(".json")
        assert sha(mark)==saved["hashes"][str(seed)]
        v=read(mark)
        assert v["spec"]["training"]==saved["paired"] and v["spec"]["n"]==decide()["counts"]["n"]
        assert v["spec"]["seed"]==seed and v["spec"]["parameters"]==HYPER and v["weights"]==sha(path)
        result[seed]=path
    return result


def optimize(physical):
    if CONTRACT.exists():return verify_weights()
    start=monotonic()
    policy=decide()
    jobs,new,original,pairs,order=derive(policy["pairs"])
    assert sum(a!=b for a,b in zip(original,pairs,strict=True))==policy["counts"]["changed"]
    reuse=pairs==original
    card_=None
    if not reuse:
        hardware(physical)  # Physical 0/1 on ustc use logical 2/3. Refuse any other card before model load.
        llm=Model(WIRES/"optimizer.sqlite",physical)
        card_=llm.device
        llm.model.requires_grad_(False)
        try:
            features=capture_saved(llm,A,jobs)
            with patch.object(rt,"feature_key",setup):
                if new:
                    with patch.multiple(rt,FEATURE_DIR=WIRE_CACHE/"features",weights_ready=lambda _:CONTRACT):
                        features.update(capture_saved(llm,A,new))
                with patch.object(rt,"checkpoint",lambda s,k,b:path_for(b)):
                    for seed in SEEDS:
                        fit(llm,A,ADD,seed,pairs,order,features,{**jobs,**new})
        finally:llm.close()
    files={str(b):sha((checkpoint(A,PRIZE,b) if reuse else path_for(b)).with_suffix(".json"))for b in SEEDS}
    publish(CONTRACT,dict(credit=sha(REWARD),program=sha(Path(__file__)),original=sha(weights_ready(A)),inputs=sha(REG),
           paired=digest(pairs),hashes=files,reuse=reuse,added=len(new),device=card_,seconds=monotonic()-start,utc=utc()))
    return verify_weights()


def generated():
    v=read(PRODUCTION)
    assert v["contract"]==sha(CONTRACT) and v["source"]==sha(SELECTED/B/"complete.json")
    samples=[]
    for b,p in verify_weights().items():
        tag=new_tag(ADD,b)
        q=WIRES/(tag+".json")
        assert sha(q)==v["shas"][tag]
        sig=dict(train=sha(CONTRACT),seed=b,model=sha(p))
        rows=fetch_rows(q,B,tag,sig)
        with updated():
            for row in rows:
                assert row["key"]==coded(sig["model"],prompt(row["task"],B,row["i"]),0)
        samples.extend(rows)
    assert len(samples)==len(list(queries(B)))*len(SEEDS)
    return samples


def emit(physical):
    if PRODUCTION.exists():return generated()
    start=monotonic()
    roots=verify_weights()
    prior=ensure(B,PRIZE)
    cache={}
    for b in SEEDS:
        q=SELECTED/B/(new_tag(PRIZE,b)+".json")
        assert sha(q)==prior["outputs"][new_tag(PRIZE,b)]
        cache[sha(checkpoint(A,PRIZE,b))]=read(q)["leads"]
    hashes={};llm=None
    try:
        for b,p in roots.items():
            tag=new_tag(ADD,b)
            path=WIRES/(tag+".json")
            sig=dict(train=sha(CONTRACT),seed=b,model=sha(p))
            h=sig["model"]
            if h in cache and not path.exists():
                publish(path,dict(spec=key(B,tag,sig),leads=[dict(r,tag=tag)for r in cache[h]],
                             reused=h,seconds=0.,utc=utc()))
            if path.exists():rows=fetch_rows(path,B,tag,sig)
            else:
                if llm is None:
                    hardware(physical)  # Launcher remaps ustc 0/1 to CUDA 2/3, verified RTX 3090 only.
                    llm=Model(WIRES/"requests.sqlite",physical)
                    llm.model.requires_grad_(False)
                adapter=load_adapter(llm.model,p).eval()
                with updated(),intercept(llm.model,adapter),patch.object(llm,"key",lambda q,n:coded(h,q,n)):
                    rows=write(llm,B,tag,path,signature=sig)
                del adapter
            cache[h]=rows
            hashes[tag]=sha(path)
            print(utc(),tag,Counter(a["status"]for a in rows),flush=True)
    finally:
        if llm:llm.close()
    publish(PRODUCTION,dict(contract=sha(CONTRACT),source=sha(SELECTED/B/"complete.json"),shas=hashes,
                 seconds=monotonic()-start,utc=utc(),card=llm.device if llm else None))
    return generated()


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("step",choices=("pairs","fit","generate","verify"))
    p.add_argument("--physical",type=int,choices=(0,1))
    args=p.parse_args()
    with enter("refit_policy"):
        if args.step=="pairs":print(decide()["counts"])
        elif args.step=="fit":print(len(optimize(args.physical)))
        else:
            if args.step=="verify":assert PRODUCTION.exists()
            print(len(emit(args.physical)))
