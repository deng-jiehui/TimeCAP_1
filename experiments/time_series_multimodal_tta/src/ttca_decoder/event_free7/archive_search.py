"""Content search over public releases. Same scorer, inclusion rules and reader for all routes."""
from collections import Counter
from functools import lru_cache
import math
import re
import numpy as np
from free_config import SPEC,TASKS,DAY,HOURS,BUDGET,read,digest
from make_index import load_pool
from vector_full import verify as vectors
from baseline import load
from opening import context,stamp,checked_first,DIR
from inputs import clean

# This includes both headline and the entire body, not the top embedding window.
WORD=re.compile(r"[a-z0-9]+")
PASSAGE=288
ARMS=("base","auto","auto_equal","auto_first","first","fixed_follow","blind","agent",
      "headlines","no_periodic","auto_no_periodic","event_first","event_auto")
PRIMARY=(("agent","base"),("agent","auto"),("agent","auto_equal"))
PAIRS=PRIMARY+(("agent","first"),("agent","fixed_follow"),("agent","blind"),("agent","headlines"),
               ("auto","base"),("first","auto_first"),("agent","no_periodic"),("no_periodic","base"),
               ("no_periodic","auto_no_periodic"),("auto_no_periodic","base"),
               ("event_first","event_auto"),("event_first","base"),("event_auto","base"))
EVIDENCE=("full","headline")


def words(text):
    return WORD.findall(text.lower())


def passage(body,need):
    # Locate a contiguous window anywhere in a long document, with no exposure to the query policy.
    terms=set(words(need))
    parts=body.split()
    if len(parts)<=PASSAGE:
        return body,0,len(parts)
    starts=list(range(0,len(parts)-PASSAGE,PASSAGE//3))+[len(parts)-PASSAGE]
    def relevance(i):
        counts=Counter(words(" ".join(parts[i:i+PASSAGE])))
        return sum(math.log1p(counts[w]) for w in sorted(terms) if len(w)>=3),-i
    pos=max(starts,key=relevance)
    return " ".join(parts[pos:pos+PASSAGE]),pos,len(parts)


class Catalog:
    def __init__(self,docs,views,similarity):
        self.docs=docs
        self.views=views
        self.sim=similarity
        self.bags=[Counter(words(d["title"]+" "+d["body"])) for d in docs]
        self.lengths=[sum(v.values()) for v in self.bags]
        assert all(self.lengths)
        for t in similarity:
            assert np.isfinite(similarity[t]).all() and len(similarity[t])==len(docs)

    def search(self,t,uid,text,exclude=-1,events=False):
        v=self.views[uid]
        # Never compute document frequencies, normalization or tie-breaks using invisible text.
        pool=[i for i in v["eligible"] if i!=exclude and
              (not events or not self.docs[i]["periodic"])]
        if not text.strip() or not pool:
            return -1
        n=len(pool)
        age=[v["cutoff"]-self.docs[i]["ts"] for i in pool]
        assert all(0<x<=HOURS*3600 for x in age)
        terms=sorted(set(words(text)))
        avg=sum(self.lengths[i] for i in pool)/n
        bags=[self.bags[i] for i in pool]
        idf={w:math.log((n+1)/(.5+sum(w in b for b in bags))) for w in terms}
        value=[]
        for i,b in zip(pool,bags,strict=True):
            k=1.2*(.25+.75*self.lengths[i]/avg)
            value.append(math.fsum(idf[w]*b[w]*2.2/(b[w]+k) for w in terms if w in b))
        scale=max(1.,max(value))
        # Same coefficients as the original 9B retrieval engine in event_only7/events.py.
        def rank(j):
            idx=pool[j]
            score=self.sim[t][idx]+.20*value[j]/scale-.04*math.log1p(age[j]/DAY)
            return (round(float(score),7),-age[j],self.docs[idx]["content"])
        return pool[max(range(n),key=rank)]

    @lru_cache(maxsize=8192)
    def excerpt(self,t,uid,idx,summary):
        v=self.views[uid]
        assert idx in v["eligible"]
        item=self.docs[idx]
        head=(f'{item["issuer"]} | available by {stamp(item["ts"])} | '
              f'{(v["cutoff"]-item["ts"])/3600:.1f} hours before cutoff | {clean(item["title"])}')
        body,pos,size=passage(item["body"],SPEC[t]["question"]+" "+summary)
        return head,clean(body),pos,size


def catalog():
    assert checked_first()
    return Catalog(*load_pool(),vectors())


def prepare(t,cat):
    z=load(t)
    rows=read(DIR/(t+".json"))["rows"]
    result=[]
    for i,r in enumerate(rows):
        uid=r["id"]
        v=cat.views[uid]
        assert uid==z["ids"][i] and v["cutoff"]==z["times"][i] and v["end"]==z["end"][i]
        summary=clean(str(z["summary"][i]))
        auto=SPEC[t]["question"]+" "+summary
        first=cat.search(t,uid,r["query"])
        a=cat.search(t,uid,auto)
        b=cat.search(t,uid,auto,a) if a>=0 else -1
        common=cat.search(t,uid,auto,first) if first>=0 else -1
        free_event=cat.search(t,uid,r["query"],events=True)
        auto_event=cat.search(t,uid,auto,events=True)
        result.append(dict(id=uid,phase=str(z["phase"][i]),first=first,query=r["query"],status=r["status"],
                           support=len(v["eligible"]),summary=summary,state=context(t,z,i),auto=[a,b],
                           common=common,free_event=free_event,auto_event=auto_event))
    return result


def follow_prompt(t,r,cat,blind):
    if r["first"]<0 or r["support"]<2:
        return None
    head,body,_,_=cat.excerpt(t,r["id"],r["first"],r["summary"])
    if blind:
        body="[text hidden]"
    return (r["state"]+"\nFirst query: "+r["query"]+"\nFirst hit: "+head+"\n"+body+
            "\nYou have one remaining archive lookup. Identify a fact still missing for this forecast. "
            "Consider a specific local detail, a timing or scope mismatch, or contrary evidence. "
            "If another release might resolve it, write a NEW short English search query with the "
            "entity and concrete terms likely in the missing report. Do not repeat the first search. "
            "If no additional evidence is needed, output STOP. Output only one line, no date or explanation.")


def routes(t,r,cat,follow):
    first=r["first"]
    replies={}
    for kind in ("agent","blind"):
        event=follow[kind]
        replies[kind]=(cat.search(t,r["id"],event["query"],first) if event["status"]=="search" else -1)
    actual=[first,replies["agent"]]
    valid=sum(i>=0 for i in actual)
    auto=r["auto"]
    # Equalized automatic is an audit using the same number per origin. Full automatic always gets two.
    plan=dict(base=[-1,-1],auto=auto,auto_equal=auto[:valid]+[-1]*(BUDGET-valid),auto_first=[auto[0],-1],
              first=[first,-1],fixed_follow=[first,r["common"]],blind=[first,replies["blind"]],
              agent=actual,headlines=actual,
              no_periodic=[i if i>=0 and not cat.docs[i]["periodic"] else -1 for i in actual],
              auto_no_periodic=[i if i>=0 and not cat.docs[i]["periodic"] else -1 for i in auto],
              event_first=[r["free_event"],-1],event_auto=[r["auto_event"],-1])
    assert tuple(plan)==ARMS
    for indices in plan.values():
        assert len(indices)==BUDGET and (indices[0]<0 or indices[0]!=indices[1])
        assert all(i==-1 or i in cat.views[r["id"]]["eligible"] for i in indices)
    assert sum(i>=0 for i in plan["auto_equal"])==valid
    return plan


def reading(t,r,i,cat,kind):
    head,body,pos,size=cat.excerpt(t,r["id"],i,r["summary"])
    if kind=="headline":
        body="[text hidden]"
    labels=SPEC[t]["classes"]
    menu="\n".join(chr(j+65)+" "+name for j,name in enumerate(labels))
    option=chr(65+len(labels))
    prompt=(r["state"]+"\nPublic release: "+head+"\n"+body+
            "\nDoes this report add specific evidence for one of the future outcomes, beyond the observed "
            "history? Check the target location or population, indicator and time window. A past observation "
            "alone, a mention, omitted details or silence is insufficient. Base your answer on the release, "
            "not which outcome is most likely beforehand. If weak, irrelevant, stale, already known, or "
            "direction unclear, choose "+option+". Answer one letter only.\n"+menu+"\n"+option+" No new direct evidence.")
    meta=dict(index=i,kind=kind,uid=cat.docs[i]["uid"],offset=pos if kind=="full" else -1,
              words=len(body.split()) if kind=="full" else 0,total=size,prompt=digest(prompt))
    return prompt,meta
