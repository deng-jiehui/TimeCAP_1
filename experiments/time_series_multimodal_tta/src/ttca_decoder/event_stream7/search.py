"""As-of search. No current values, decisions or simulated posteriors are visible to the policy."""
from stream_config import *
from act import target
from replay import eligible,neighbors,BUDGET
from embed import vec,semantic,formatted,state_query,auto
from build_bank import archive,candidates
from stream_base import load
from collections import Counter,defaultdict
from functools import lru_cache
from inputs import clean
from archive_search import words
import math


@lru_cache(maxsize=7)
def data(t):
    return load(t)


@lru_cache(maxsize=None)
def bag(uid):
    d=archive()[0][uid]
    # Lexical matching can hit the last paragraph; the short semantic code is complementary.
    terms=words(d["headline"]+" "+d["display"]+" "+d["body"])
    return Counter(terms),len(terms)


def lexical(q,docs):
    if not docs or not q:return np.zeros(len(docs))
    terms=sorted(set(words(q)))
    index=[bag(d["uid"]) for d in docs]
    mean=sum(n for _,n in index)/len(docs)
    weights={w:math.log((len(docs)+1)/(.5+sum(w in b for b,_ in index))) for w in terms}
    scores=[]
    for b,n in index:
        k=1.2*(.25+.75*n/max(mean,1))
        scores.append(math.fsum(weights[w]*b[w]*2.2/(b[w]+k) for w in terms if w in b))
    return np.array(scores)/max(1.,max(scores))


@lru_cache(maxsize=16000)
def trust(t,i):
    # Expected benefit of the source in earlier, already resolved, similar contexts.
    prev=neighbors(t,data(t),i)
    by_source=defaultdict(list)
    for dist,r in prev:
        group=defaultdict(list)
        for o in r["outcomes"]:group[o["source"]].append(o["reward"])
        for key,values in group.items():
            by_source[key].append((1./(1.+dist),np.mean(values)))
    estimates={}
    for key,batch in by_source.items():
        w,y=np.array(batch).T
        # Self-normalized credit, with a null prior of one observation.
        estimates[key]=float((w@y)/np.sqrt(1.e-12+(w*w)@(y*y)+np.mean(y*y)))
    return estimates


@lru_cache(maxsize=24000)
def match(t,i,query,subset="events",variant="hybrid",avoid=""):
    stock=[d for d in candidates(t)[i] if eligible(d,subset) and d["uid"]!=avoid]
    if not query or not stock:return ()
    z=data(t)
    age=np.array([max(0,int(z["times"][i])-d["ts"]) for d in stock],float)/DAY
    ref=vec(state_query(t))
    raw=vec(formatted(query))
    value=np.array([vec(semantic(d)) for d in stock])
    text=lexical(query,stock)
    # Shared score; changing the query changes both lexical matching and semantic matching.
    score=.5*(value@ref+value@raw)+.2*text-.04*np.log1p(age)
    if variant=="experience":
        prior=trust(t,i)
        score+=.2*np.tanh([prior.get(d["source"],0.) for d in stock])
    elif variant=="semantic":score=value@ref+.2*text-.04*np.log1p(age)
    elif variant!="hybrid":raise ValueError(variant)
    pairs=sorted(zip(score,stock),key=lambda x:(round(float(x[0]),7),x[1]["ts"],x[1]["content"]),reverse=True)
    return tuple(d["uid"] for _,d in pairs)


@lru_cache(maxsize=90)
def actions(name,t,split):
    doc=read(target(name,split,t))
    assert doc["config"]["base"]==sha(SCREEN)
    return {r["i"]:r for r in doc["rows"]}


def query_for(t,i,name,split):
    if name=="auto":return auto(t,data(t),i)
    if name=="question":return SPEC[t]["question"]
    rr=actions(name,t,split).get(i)
    if not rr:return ""
    assert rr["id"]==data(t)["ids"][i]
    return rr["query"] if rr["status"]=="search" else ""


def route(t,i,split,first="auto",subset="events",rank="hybrid",follow="",budget=BUDGET):
    assert 0<=budget<=BUDGET
    if not budget:return ()
    q=query_for(t,i,first,split)
    docs=match(t,i,q,subset,rank)
    if not docs or budget==1:return docs[:budget]
    if follow:
        item=actions(follow,t,split).get(i)
        if not item:return docs[:1]
        assert item["first"]==docs[0]
        q=query_for(t,i,follow,split)
    return docs[:1]+match(t,i,q,subset,rank,docs[0])[:1]


def text(uid):
    return archive()[0][uid]


def training_example(t,z,i):
    """Closest distinct favorable and harmful training cases; no later outcomes."""
    groups=neighbors(t,z,i)
    chosen=[]
    for sign in (1,-1):
        seen={o["uid"] for _,o in chosen}
        items=[(sign*v["reward"]/(1.+dist),r,v) for dist,r in groups for v in r["outcomes"]
                if sign*v["reward"]>0 and v["uid"] not in seen]
        if items:
            _,row,item=max(items,key=lambda x:x[0])
            chosen.append((row,item))
    return chosen
