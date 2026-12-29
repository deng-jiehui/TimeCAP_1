"""One returned record per route, with matching automated candidates and counterfactual controls."""
from change_vectors import *
from numeric_contract import extract,ordered,moved,ORDERS,test as contract_test
from source_choices import top
from lookup import documented,wants_interval
from evidence_response import impossible
from contextlib import contextmanager
import expanded,claim_text

CHECKS=DEST/"assignments.json"
ROUTES=("automatic","historical","calendar","unaided","informed","revised","ledger","given","partner",
        "overlap","goal_auto","prose_only","structured_only","older")
GATE=("overlap","goal_auto")


def rank(t,i,q,n,scope="new"):
    keys=keys_for(t,i,n) if scope=="new" else pool(t,i,"practice","fixed")
    def available(s,j,_):
        assert (s,j)==(t,i)
        return [one(u) for u in keys]
    with patch.multiple(expanded,record=one,data=clock,retrieved=available):
        return expanded.ranked(t,i,q,"change_"+scope+"_"+str(n),"hybrid")


def typed(keys,words,t,i):
    if not words or impossible(words):return ()
    if not wants_interval(words):return keys
    z=clock(t)
    return tuple(k for k in keys if documented(one(k),z["times"][i],z["end"][i],PLACES[t]))


def trusted(t,order):
    return sorted(order,key=lambda k:-skill(t,one(k)))


@lru_cache(maxsize=512)
def route(t,i):
    assert i in index(t,"forward")
    z=clock(t)
    basic=auto(t,z,i)
    duration=default(t,i)
    text=request(t,i,"ledger")
    period=hours(text,duration)
    auto_list=rank(t,i,basic,duration)
    classic=trusted(t,auto_list)
    result={"automatic":top(auto_list),"historical":top(classic)}
    direct=[k for k in classic if documented(one(k),z["times"][i],z["end"][i],PLACES[t])]
    result["calendar"]=top(direct or classic)
    for name in AGENTS:
        q=request(t,i,name)
        result[name]=top(rank(t,i,q,hours(q,duration)))
    ordered_=rank(t,i,text,period)
    shared=rank(t,i,basic,period)
    result["given"]=top(shared) if text else ""
    result["partner"]=top(trusted(t,shared)) if text else ""
    result["overlap"]=top(typed(ordered_,text,t,i))
    result["goal_auto"]=top(typed(trusted(t,shared),text,t,i))
    result["prose_only"]=top([k for k in ordered_ if readable(one(k))])
    result["structured_only"]=top([k for k in ordered_ if one(k)["level"]])
    result["older"]=top(rank(t,i,text,duration,"old"))
    assert set(result)==set(ROUTES)
    for key in result.values():
        if key:assert valid(one(key),PLACES[t],z["times"][i],z["end"][i])
    return result


@contextmanager
def using_text():
    with patch.multiple(claim_text,doc=one,intervals=intervals,view=clock):
        yield


def programs(t,i,selected):
    with using_text():
        yield "read","",claim_text.prompt_score(t,i,"","read")
        for key in sorted(set(selected.values())-{""}):
            for mode in ("read","title"):
                yield mode,key,claim_text.prompt_score(t,i,key,mode)
            if extract(one(key)):
                for version in ORDERS:
                    text=ordered(one(key),version)
                    with patch.object(claim_text,"excerpt",return_value=text):
                        job=claim_text.prompt_score(t,i,key,"read")
                    yield version,key,job
        q=request(t,i,"ledger")
        for key in sorted({selected[k] for k in GATE}-{""}):
            assert q
            yield "check",key,claim_text.prompt_check(t,i,key,q)


def enrollment():
    return dict(program=sha(Path(__file__)),generator=sha(CALLS),verified=sha(FINISH),ledger=sha(ACCESS),
          index=sha(INDEXED),contract=sha(DIR/"numeric_contract.py"),screen=sha(PREFLIGHT),
          policy=ROUTES,sha=sha(INDEX_NOTE),earlier=sha(CREDIT),control=sha(WORKSHOP))


def enroll():
    started=monotonic()
    verified()
    safety=contract_test()
    enrolled={}
    candidates=Counter()
    shape=Counter()
    for t in TASKS:
        enrolled[t]={}
        for i in index(t,"forward"):
            selected=route(t,i)
            enrolled[t][str(i)]=selected
            for key in set(selected.values())-{""}:
                d=one(key)
                evidence=extract(d)
                if evidence:
                    x="nonflat" if moved(evidence) else "identical"
                    if x=="identical":assert len({ordered(d,v)for v in ORDERS})==1
                elif readable(d):x="prose"
                else:x="other"
                shape[x]+=1
            candidates.update({k:int(bool(v)) for k,v in selected.items()})
    spec=dict(signature=enrollment(),traces=enrolled,candidates=dict(candidates),shape=dict(shape),tested=safety)
    if not CHECKS.exists():
        assert not PACKAGE.exists() and not PREDICTION.exists()
        publish(CHECKS,dict(data=spec,seconds=monotonic()-started,utc=utc()))
    assert digest(read(CHECKS)["data"])==digest(spec)
    return spec


if __name__=="__main__":
    v=enroll()
    print(v["shape"],v["candidates"],flush=True)
