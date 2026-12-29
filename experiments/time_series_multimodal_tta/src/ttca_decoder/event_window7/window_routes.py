"""Factorial search study. The agent chooses its own words, never the forecasting features."""
from first_request import *
from catalog_search import first,earlier_trust,auto
from clock_query import queries
from evidence_response import impossible
from lookup import wants_interval,documented
from source_choices import top
from contextlib import contextmanager
import expanded,claim_text

def ranked(t,i,p,kind,words):
    def catalog(a,j,scope):
        assert a==t and j==i
        return [all_doc(k) for k in pool(a,j,p,kind)]
    with patch.multiple(expanded,record=all_doc,data=view,retrieved=catalog):
        return expanded.ranked(t,i,words,"windows_"+p+"_"+kind,"hybrid")


def overlap(t,i,k):
    v=view(t)
    return documented(all_doc(k),v["times"][i],v["end"][i],PLACES[t])


def verified_order(t,i,keys,q):
    if not q or impossible(q):return ()
    if wants_interval(q):return tuple(k for k in keys if overlap(t,i,k))
    return keys


# One read regardless of route. Non-meter documents are identical across the two views.
DIRECT=("new_auto","given_auto","new_strong","given_strong","clock_default","clock_dynamic",
        "meter_default","meter_dynamic","meter_trigger","direct_fixed","direct_given","direct_asked")
CHECKED=("proof_default","agent_dynamic","check_auto","check_strong")
HIDDEN={"agent_title_window":"agent_dynamic","clock_title_window":"clock_dynamic",
        "auto_title_window":"new_auto","agent_no_data":"agent_dynamic"}
BASE=("regular","auto","strong","paired","free","clock","agent","same_auto","same_strong")


@lru_cache(maxsize=None)
def selections(t,p,i):
    assert i in points(t,p)
    q=query(t,p,i)
    a=auto(t,view(t),i)
    trust=earlier_trust(t,i)
    result={}
    for j,kind in enumerate(SIZE):
        generic=ranked(t,i,p,kind,a)
        targeted=ranked(t,i,p,kind,q)
        strong=sorted(generic,key=lambda k:-trust.get(all_doc(k)["source"],0.))
        meter=top([k for k in generic if all_doc(k)["source"]==METER])
        result[("new_auto","given_auto")[j]]=top(generic)
        result[("new_strong","given_strong")[j]]=top(strong)
        result[("clock_default","clock_dynamic")[j]]=top(targeted)
        result[("proof_default","agent_dynamic")[j]]=top(verified_order(t,i,targeted,q))
        result[("meter_default","meter_dynamic")[j]]=meter
        result[("direct_fixed","direct_given")[j]]=meter or top(generic)
        if j:
            result["check_auto"]=top(verified_order(t,i,generic,q))
            result["check_strong"]=top(verified_order(t,i,strong,q))
            result["meter_trigger"]=meter if MEASURE_NEEDED.search(q) and not impossible(q) else ""
            result["direct_asked"]=result["meter_trigger"] or top(targeted)
    assert set(result)==set(DIRECT+CHECKED)
    result.update({name:result[arm] for name,arm in HIDDEN.items()})
    assert all(not k or k in pool(t,i,p,"asked")+pool(t,i,p,"fixed") for k in result.values())
    return result


@contextmanager
def reads():
    with patch.multiple(claim_text,doc=all_doc,intervals=full_intervals):
        yield


def requests(t,p,i):
    q=query(t,p,i)
    routes=selections(t,p,i)
    with reads():
        yield "read","",claim_text.prompt_score(t,i,"","read")
        for k in sorted(set(routes.values())-{""}):
            yield "read",k,claim_text.prompt_score(t,i,k,"read")
        for k in sorted({routes[x] for x in CHECKED}-{""}):
            assert q and not impossible(q)
            yield "check",k,claim_text.prompt_check(t,i,k,q)
        for k in sorted({routes[x] for x in HIDDEN if x!="agent_no_data"}-{""}):
            yield "title",k,claim_text.prompt_score(t,i,k,"title")


def matches():
    stats=Counter()
    for t in TASKS:
        for p in STAGES:
            for i in points(t,p):
                q=query(t,p,i)
                h=default(t,i)
                for k in pool(t,i,p,"asked"):
                    if all_doc(k)["source"]==METER:assert all_doc(k)["level"][0]==hours(q,h)
                z=selections(t,p,i)
                for name,k in z.items():
                    if k:assert valid(all_doc(k),PLACES[t],view(t)["times"][i],view(t)["end"][i])
                if hours(q,h)==h:
                    for left,right in (("clock_default","clock_dynamic"),("new_auto","given_auto"),
                                        ("meter_default","meter_dynamic"),("proof_default","agent_dynamic")):
                        assert z[left]==z[right]
                stats[p+"_reads"]+=int(bool(z["clock_dynamic"]))
                stats[p+"_queried"]+=int(bool(q))
                stats[p+"_exact_effect"]+=int(z["clock_dynamic"]!=z["clock_default"])
                stats[p+"_agent_meter"]+=int(bool(z["meter_dynamic"]) and z["meter_dynamic"]==z["clock_dynamic"])
    return dict(stats)


if __name__=="__main__":
    verify_extra()
    print(matches())
