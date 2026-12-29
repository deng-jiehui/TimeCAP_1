"""Attribute training trajectories without asking for additional predictions or evaluation outcomes."""
from retrieval_credit import *
from clock_query import markers
from collections import defaultdict
import csv

DIAG=RUN/"training_audit"
ORDINARY="ordinary"


def compared(records,reference):
    # Compare routes with the same unit of assignment. Mark fallback even when there is no returned text.
    out=[]
    for r in records:
        same=reference[r["id"]]
        cold_=same[BASIC]
        auto_=same["auto"]
        title=r["raw"].partition("|")[0].strip() if "|"in r["raw"]else ""
        new_doc=bool(r["uid"])and all(r["uid"]!=same[a]["uid"]for a in COLD)
        new_passage=bool(r["uid"])and all(r["passage"]!=same[a]["passage"]for a in COLD)
        other=bool(r["uid"])and r["uid"]!=auto_["uid"]
        # Only training dates previously permitted to use an outcome have any nonempty value.
        seen=r["impact"]!=""
        assert seen==(r["task"]in scope())
        delta=float(r["impact"])if seen else None
        def margin(base):return delta-float(base["impact"]) if seen else None
        pieces=r["raw"].casefold().split()
        out.append(dict(stage=r["stage"],task=r["task"],id=r["id"],route=r["route"],
             title=title,uid=r["uid"],source=r["source"],searched=r["status"]=="search",
             invalid=r["status"]=="invalid",stop=r["status"]=="stop",read=bool(r["uid"]),
             prose=r["prose"]=="True",literal=r["quoted"]=="True",answered=r["agrees"]=="True",
             both=r["accepted"]=="True",date=bool(re.search(r"\b20[12]\d\b",r["raw"])),
             repeated=max(Counter(pieces).values(),default=0),new_doc=new_doc,new_passage=new_passage,
             new_vs_all=bool(new_doc and other),other_auto=other,
             changed_lead=title.casefold()!=cold_["raw"].partition("|")[0].strip().casefold(),
             different_cold=bool(r["uid"])and r["uid"]!=cold_["uid"],
             useful=seen and delta>0,harm=seen and delta<0,changed=r["changed"]=="1",
             gain=delta,versus_cold=margin(cold_),versus_auto=margin(auto_),
             **markers(r["raw"],int(r["cutoff"]))))
    return out


def summarise(rows):
    out=[]
    for route in sorted(set(x["route"]for x in rows)):
        group=[x for x in rows if x["route"]==route]
        known=[x for x in group if x["gain"] is not None]
        distinct={x["title"].casefold() for x in group if x["searched"] and x["title"]}
        sums={a:sum(x[a]for x in group)for a in ("searched","invalid","stop","read","prose","literal","answered",
             "both","date","new_doc","new_passage","new_vs_all","other_auto","changed_lead","different_cold",
             "useful","harm","changed","possible_future_observation")}
        more={k:np.mean([x[k]for x in known])if known else None for k in ("gain","versus_cold","versus_auto")}
        positions=sum(x["new_doc"] and x["both"]for x in group)
        out.append(dict(stage=group[0]["stage"],route=route,assigned=len(group),qualified=len(known),
            **sums,distinct_topics=len(distinct),new_verified=positions,**more))
    return out


def credit_order(stage,items):
    # How often do lexical support and prediction payoff actually disagree on the same two alternatives?
    groups=defaultdict(dict)
    for p in items:
        assert p["objective"] not in groups[p["id"]]
        groups[p["id"]][p["objective"]]=p
    by_item=[]
    for ident,x in groups.items():
        a=x.get("relevance",{})
        b=x.get("impact",{})
        pair=lambda obj:[obj.get("positive",""),obj.get("negative","")]
        if not a:tag="only_outcome"
        elif not b:tag="only_relevance"
        elif pair(a)==pair(b):tag="aligned"
        elif pair(a)==pair(b)[::-1]:tag="opposite"
        elif pair(a)[0]==pair(b)[0]:tag="same_winner"
        elif pair(a)[0]==pair(b)[1]or pair(a)[1]==pair(b)[0]:tag="crossed"
        else:tag="different"
        by_item.append(dict(stage=stage,id=ident,task=(a or b)["task"],relevance=pair(a),
            impact=pair(b),verdict=tag,prioritized_stop=b.get("positive")=="abstain",
            winner=(b or a)["preferred"],runner=(b or a)["rejected"]))
    return by_item


def report():
    t0=monotonic()
    dest=DIAG/"complete.json"
    spec=dict(program=sha(Path(__file__)),source={s:sha(preference_file(s)) for s in EPOCHS})
    if not dest.exists():
        all_cases=[]
        all_pairs=[]
        aggregate=[]
        for s in EPOCHS:
            info_=feedback(s)
            rows=list(csv.DictReader((CREDITS/s/"assignments.csv").open()))
            groups=defaultdict(dict)
            for r in rows:groups[r["id"]][r["route"]]=r
            cases=compared(rows,groups)
            all_cases+=cases
            aggregate+=summarise(cases)
            for which,items in info_["pairs"].items():
                all_pairs.extend([dict(group=which,**v) for v in credit_order(s,items)])
        files={}
        for k,v in (("cases",all_cases),("summary",aggregate),("preference",all_pairs)):
            files[k]=table(DIAG/(k+".csv"),v)
        publish(dest,dict(spec=spec,files=files,scope=scope(),utc=utc(),seconds=monotonic()-t0))
    stored=read(dest)
    assert stored["spec"]==spec
    for k,h in stored["files"].items():assert sha(DIAG/(k+".csv"))==h
    print((DIAG/"summary.csv").read_text())


if __name__=="__main__":report()
