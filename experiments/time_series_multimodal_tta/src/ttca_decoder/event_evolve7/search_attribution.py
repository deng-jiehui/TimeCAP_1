"""Descriptive breakdown from signed comparison files. No access to dataset labels and no model calls."""
from retrieval_result import checks,verified,TASKS,SEEDS,PRIZE,BASIC,FIXED,series,scope,read,sha,table,publish,FINAL,RUN,utc
from news_print import all_keys,full,readable,stamp
from pathlib import Path
import csv
import numpy as np
from collections import defaultdict,Counter

OUT=RUN/"search_attribution"
FROZEN=OUT/"complete.json"
REFS=("auto",BASIC,FIXED,"historical")


def rows(phase,filename):
    return list(csv.DictReader((FINAL.parent/phase/(filename+".csv")).open()))


def difference(q,ref):
    if not q["uid"]:return "no_evidence"
    if not ref["uid"]:return "only_agent"
    if q["checksum"]==ref["checksum"] and q["uid"]==ref["uid"]:return "same_passage"
    if q["uid"]==ref["uid"]:return "same_article_new_passage"
    return "another_text" if q["text"]=="True" else "another_record"


def compare_all(phase):
    bank=verified(phase)
    request={(x["id"],x["route"]):x for x in rows(phase,"requests")}
    decision={(x["id"],int(x["seed"]),x["agent"]):x for x in rows(phase,"searches")}
    origins={(x["id"],x["arm"]):x for x in rows(phase,"effects")}
    reference=[a for a in REFS if a!=FIXED or phase=="later"]
    matched=[]
    votes=[]
    facts=[]
    for t in TASKS:
        z=bank[t]
        arms=list(z["arms"])
        for i,item in enumerate(z["ids"]):
            opts=all_keys(t,phase,i)
            available=sum(readable(full(k))for k in opts)
            for seed_no,b in enumerate(SEEDS):
                agent=request[item,series(PRIZE,b)]
                score=decision[item,b,PRIZE]
                assert agent["uid"]==score["uid"]
                j=arms.index(PRIZE)
                p=z["p"][j,seed_no,i]
                prior=z["p"][0,seed_no,i]
                title=z["p"][arms.index("impact_title"),seed_no,i]
                if agent["uid"]:
                    assert agent["uid"] in opts and int(agent["published"])<=int(agent["cut"])
                facts.append(dict(phase=phase,id=item,task=t,date=z["dates"][i],seed=b,news_available=available,
                    evidence_available=len(opts),assignment=agent["status"],query=agent["query"],
                    topic=agent["topic"],source=agent["source"],title=agent["title"],url=agent["url"],
                    cutoff=stamp(int(agent["cut"])),published=stamp(int(agent["published"]))if agent["uid"]else "",
                    exact=agent["quoted"],direct=agent["agrees"],both=score["verified"],uid=agent["uid"],
                    start=agent["start"],finish=agent["finish"],slot=agent["slot"],was_text=agent["text"],
                    prior=prior.tolist(),after=p.tolist(),title_alone=title.tolist(),class_changed=int(prior.argmax()!=p.argmax()),
                    title_class_changed=int(title.argmax()!=p.argmax()),prior_correction=score["correction"],
                    gain=score["gain"],possible_future=score["future"]))
                for other in reference:
                    check=request[item,series(other,b)]
                    control=decision[item,b,other]
                    result=difference(agent,check)
                    different=int(np.any(p!=z["p"][arms.index(other),seed_no,i]))
                    change=int(score["prediction"]!=control["prediction"])
                    gain=float(score["gain"])-float(control["gain"])
                    hit=int(score["correction"])-int(control["correction"])
                    assert not change or different
                    assert abs(hit)<=change
                    if result=="same_passage":
                        assert not different and gain==0 and not change
                    matched.append(dict(phase=phase,reference=other,task=t,id=item,seed=b,comparison=result,
                          treated_text=int(agent["text"]=="True"),control_text=int(check["text"]=="True"),
                          same_heading=int(agent["title"]==check["title"]),both=int(score["verified"]=="True"),
                          agent=agent["uid"],control=check["uid"],different=different,changed=change,
                          fixed=int(hit==1),harmed=int(hit==-1),gain=gain))
            for other in ["regular",*reference,"impact_title","impact_remove_text","impact_static"]:
                group=PRIZE
                a=origins[item,group];c=origins[item,other]
                hit=int(a["corrected"])-int(c["corrected"])
                assert abs(hit)<=1
                votes.append(dict(phase=phase,reference=other,task=t,id=item,date=z["dates"][i],
                          new=a["vote"],prior=c["vote"],changed=int(a["vote"]!=c["vote"]),
                          fixed=int(hit==1),harmed=int(hit==-1)))
    assert len(matched)==len(decision)//(len(reference)+1 if phase!="later"else 7)*len(reference)
    return matched,votes,facts


def summary(rows):
    group=defaultdict(list)
    for v in rows:
        for category in ("all",v.get("comparison")):
            if category is None:continue
            group[v["phase"],v["reference"],category].append(v)
    out=[]
    for (s,key,name),items in group.items():
        extra={}
        if "gain"in items[0]:
            extra=dict(prob=sum(a["different"]for a in items),
                verifies=sum(a["both"]for a in items),gain=float(np.mean([v["gain"]for v in items])))
        out.append(dict(stage=s,reference=key,stratum=name,n=len(items),ids=len({a["id"]for a in items}),
                   changes=sum(a["changed"]for a in items),fixes=sum(a["fixed"]for a in items),
                   harms=sum(a["harmed"]for a in items),**extra))
    return out


def report():
    checks()
    if not FROZEN.exists():
        content=defaultdict(list)
        for phase in ("practice","later"):
            for k,arr in zip(("matched","votes","leads"),compare_all(phase),strict=True):content[k]+=arr
        content["per_assignment"]=summary(content["matched"])
        content["per_origin"]=summary(content["votes"])
        files={k:table(OUT/(k+".csv"),a)for k,a in content.items()}
        publish(FROZEN,dict(program=sha(Path(__file__)),signed=sha(FINAL),files=files,utc=utc(),
               scope="No additional inference or scoring. Descriptive strata created by the policy itself. "
                 "Seed assignments must not be counted as independent time observations."))
    note=read(FROZEN)
    assert note["signed"]==sha(FINAL)and note["program"]==sha(Path(__file__))
    for k,h in note["files"].items():assert sha(OUT/(k+".csv"))==h
    print((OUT/"per_origin.csv").read_text())


if __name__=="__main__":report()
