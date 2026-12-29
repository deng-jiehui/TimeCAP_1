"""Unconstrained words, optional explicit interval validation, and identical one-record resources."""
from claim_text import *
from clock_query import queries,phrase_at,markers

HORIZON=re.compile(r"\b(?:forecast(?:s|ed|ing)?|outlooks?|project(?:ion|ed)s?|predictions?|scheduled)\b",re.I)
REISSUE=re.compile(r"\b(?:revised|revisions?|change[ds]?|updat(?:e[ds]?|ing)|probabilit\w*|amend\w*)\b",re.I)


def wants_interval(q):
    return bool(HORIZON.search(q) and REISSUE.search(q))


def documented(d,start,end,location):
    return (valid(d,location,start,end) and d["begin"] is not None and d["until"] is not None
            and max(start,d["begin"])<min(end,d["until"]))


def overlap(t,i,k):
    z=view(t)
    return documented(doc(k),z["times"][i],z["end"][i],PLACES[t])


def qualifying(t,i,order,q):
    if wants_interval(q):return tuple(k for k in order if overlap(t,i,k))
    return order


@lru_cache(maxsize=None)
def clocked(t,p,i):
    query=phrase_at(t,p,i)
    complete=search(t,i,query)
    limited=search(t,i,query,False)
    a=routes(t,p,i)
    # A strict diagnostic of the dated revision rule; do not invent a valid interval for a bulletin.
    q=phrase(t,p,i)
    return dict(a,clock=top(complete),clock_core=top(limited),valid=top(qualifying(t,i,complete,query)),
                valid_ground=top(qualifying(t,i,search(t,i,q),q)))


def extra_jobs(t,phase):
    for i in points(t,phase):
        r=clocked(t,phase,i)
        previous=choices(t,phase,i,"early")
        for uid in sorted(set(r.values())-set(previous)-{""}):
            for mode in ("read","title"):yield i,mode,uid,prompt_score(t,i,uid,mode)
        for kind,q,methods in (("responds",phrase(t,phase,i),("ground","valid_ground","ground_core")),
          ("timed",phrase_at(t,phase,i),("clock","valid","clock_core","auto","strong","free","paired"))):
            if q:
                for uid in sorted({r[name] for name in methods}-{""}):
                    yield i,kind,uid,prompt_check(t,i,uid,q)
