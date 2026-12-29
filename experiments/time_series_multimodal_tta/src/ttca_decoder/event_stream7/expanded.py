"""Append-only release index, source-neutral matching, full-text and measurement lookups."""
from stream_config import *
from observed import PLUS,SOURCES,EDITION,documents
from build_bank import archive,candidates,check,NOTE
from embed import INDEX,vec,formatted,state_query,semantic
from search import data,query_for,trust
from replay import eligible
from novel import external
from collections import Counter,defaultdict
from functools import lru_cache
from unittest.mock import patch
from archive_search import words
import math
import reader

ROUTES=OUT/"routes"


def unit_direction(query,ref):
    residual=query-(query@ref)*ref
    length=np.linalg.norm(residual)
    return residual/length if length>1.e-5 else np.zeros_like(query)


def verify():
    all_add=read(EDITION)
    assert all_add["prior"]==sha(NOTE)
    for name in SOURCES:
        f=PLUS/(name+".json")
        entry=read(PLUS/(name+"_vectors.json"))
        assert all_add["sources"][name]==sha(f)==entry["source"]
        assert entry["vectors"]==sha(INDEX/(name+"_dev.json"))
    return sha(EDITION)


@lru_cache(maxsize=1)
def additional():
    store={}
    for name in SOURCES:
        for groups in documents(name).values():
            for group in groups:
                for d in group:
                    key=d["uid"]
                    if key in store:assert d==store[key]
                    assert key not in archive()[0]
                    store[key]=d
    return store


def record(uid):
    if uid in archive()[0]:return archive()[0][uid]
    return additional()[uid]


@lru_cache(maxsize=7)
def combined(t):
    z=data(t)
    stocks=candidates(t)
    out=[]
    for i,group in enumerate(stocks):
        q=group+[d for name in SOURCES for d in documents(name)[t][i]]
        out.append(sorted(q,key=lambda d:(d["ts"],d["uid"]),reverse=True))
    check(out,t,z)
    return out


def retrieved(t,i,kind):
    known=data(t)["fields"]
    if kind=="previous":return [d for d in candidates(t)[i] if eligible(d) and external(d,known)]
    pool=combined(t)[i]
    if kind=="full":return [d for d in pool if eligible(d)]
    if kind=="scheduled":return [d for d in pool if not eligible(d)]
    if kind=="publications":return [d for d in pool if d["kind"] in {"bulletin","news","macro_revision","calendar"}]
    if kind=="incidents":return [d for d in pool if d["kind"] in {"bulletin","news","incident","amendment","calendar"}]
    if kind=="new":return [d for d in pool if d["uid"] in additional()]
    if kind=="all":return [d for d in pool if external(d,known)]
    if kind!="fresh":raise KeyError(kind)
    return [d for d in pool if eligible(d) and external(d,known)]


@lru_cache(maxsize=12000)
def tokens(uid):
    d=record(uid)
    full=words(d["headline"]+" "+d["display"]+" "+d["body"])
    return Counter(full),len(full)


def bm25(q,docs):
    terms=set(words(q))
    index=[tokens(v["uid"]) for v in docs]
    avg=sum(n for _,n in index)/len(index)
    weight={w:math.log((len(docs)+1)/(.5+sum(w in bag for bag,_ in index))) for w in sorted(terms)}
    scores=[]
    for bag,n in index:
        k=1.2*(.25+.75*n/avg)
        scores.append(math.fsum(v*bag[w]*2.2/(bag[w]+k) for w,v in weight.items() if w in bag))
    return np.array(scores)/max(1.,max(scores))


@lru_cache(maxsize=36000)
def ranked(t,i,q,scope="fresh",method="hybrid",seen=""):
    if not q:return ()
    pool=[v for v in retrieved(t,i,scope) if v["uid"]!=seen]
    if not pool:return ()
    z=data(t)
    ref=vec(state_query(t))
    query=vec(formatted(q))
    matrix=np.stack([vec(semantic(d)) for d in pool])
    residual=unit_direction(query,ref)
    # Query-specific rank only uses as-of documents. The comparator shares this operation.
    score=.5*matrix@(query+(ref if method=="plain" else residual))
    score+=.2*bm25(q,pool)
    hours=np.array([int(z["times"][i])-d["ts"] for d in pool])/DAY
    score-=.04*np.log1p(hours)
    if method=="learned":
        past=trust(t,i)
        score+=.2*np.tanh([past.get(d["source"],0.) for d in pool])
    elif method not in ("hybrid","plain"):raise KeyError(method)
    return tuple(d["uid"] for _,d in sorted(zip(score,pool),
                     key=lambda x:(round(float(x[0]),7),x[1]["ts"],x[1]["content"]),reverse=True))


def hits(t,i,split,agent,scope="fresh",method="hybrid",seen=""):
    q=query_for(t,i,agent,split)
    return ranked(t,i,q,scope,method,seen)


def effects(t,phase,jobs):
    assert phase=="practice" or phase=="cal" or (phase=="review" and LOCK.exists())
    jobs=set(jobs)
    old={k for k in jobs if k[1] in archive()[0]}
    new=jobs-old
    before=reader.cache(t,phase,old) if old else {}
    if new:
        assert all(any(d["uid"]==k for d in combined(t)[i]) for i,k in new)
        # Identical independent per-provider response fits. An old action always reuses its
        # original readout, so an expanded pool alone cannot alter a previously opened record.
        extra=OUT/"additional_effects"/digest([verify(),sha(Path(__file__))])[:16]
        with patch.object(reader,"candidates",combined),patch.object(reader,"EFFECTS",extra):
            before.update(reader.cache(t,phase,new))
    assert set(before)==jobs
    return before
