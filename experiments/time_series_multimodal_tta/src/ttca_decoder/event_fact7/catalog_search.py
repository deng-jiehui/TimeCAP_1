"""Source-neutral ranking over the entire as-of archive with free natural language requests."""
from index_facts import *
from requests9 import question
from offer import earlier_trust
from opening import context
import expanded


def inventory(t,i,scope):
    return [doc(k) for k in listing(t,i,scope=="extended")]


@lru_cache(maxsize=16000)
def search(t,i,q,expanded_catalog=True):
    if not q:return ()
    with patch.multiple(expanded,record=doc,data=view,retrieved=inventory):
        return expanded.ranked(t,i,q,"extended" if expanded_catalog else "original","hybrid")


def label(d):
    duration=("valid interval" if d["begin"] is not None and d["until"] is not None else "published")
    return clean(d["source"]+" / "+d["kind"].replace("_"," ")+" / "+duration)


def keywords(t,i):
    return " | ".join(sorted({label(doc(k)) for k in listing(t,i)}))


def shortlist(t,i,q,cap=2):
    # Diversify the heading previews. Never hide the single top hit.
    hits=search(t,i,q)
    out=[]
    seen=set()
    for key in hits:
        src=doc(key)["source"]
        if src in seen:continue
        seen.add(src)
        out.append(key)
        if len(out)==cap:break
    if len(out)<cap:out.extend([k for k in hits if k not in out][:cap-len(out)])
    return tuple(out)


def by_skill(t,i,expanded_catalog=True):
    table=earlier_trust(t,i)
    q=auto(t,view(t),i)
    ranked=search(t,i,q,expanded_catalog)
    return tuple(sorted(ranked,key=lambda uid:-table.get(doc(uid)["source"],0.)))


def first(t,i,phase):
    assert i in points(t,phase)
    return question(t,i,phase)
