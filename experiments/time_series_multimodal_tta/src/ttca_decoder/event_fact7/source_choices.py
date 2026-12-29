"""Same corpus, same as-of boundary, and one actual read for every route."""
from catalog_search import *
from ask_facts import plans
from opportunity import training,predecessor,neighborhood,policy_margin,pair_margin
from offer import held_credit
from records import valid
import offer


def top(sequence):return sequence[0] if sequence else ""


@lru_cache(maxsize=None)
def base_routes(t,phase,i):
    assert i in points(t,phase)
    z=view(t)
    q=auto(t,z,i)
    init=first(t,i,phase)
    question=SPEC[t]["question"]
    order=search(t,i,q)
    common=top(by_skill(t,i))
    book=training(t)
    gain=held_credit(t,i,book)
    efficient=top(sorted(order,key=lambda uid:-gain.get(doc(uid)["source"],0.)))
    past=list(predecessor(t,i,book))
    w=neighborhood(-np.array([s for s,_ in past]))
    history=list(zip(w,[r for _,r in past]))
    allowed=len(order)>1 and policy_margin(history,"credit","experienced")>0.
    with patch.object(offer,"page",doc):
        switch=allowed and pair_margin(history,(efficient,q),(common,q))[0]>0.
    # Two ordinary rankings with reciprocal-rank fusion (ties resolved by the first list).
    plain=search(t,i,question)
    merged=sorted(order,key=lambda uid:order.index(uid)+plain.index(uid))
    results=dict(auto=top(order),strong=common,paired=efficient if switch else common,merged=top(merged),
          free=top(search(t,i,init)),front=top(search(t,i,init,False)),original=top(by_skill(t,i,False)),
          ordinary_core=top(search(t,i,q,False)))
    assert set(results.values())<=set(listing(t,i))|{""}
    return results


def phrase(t,phase,i):
    r=plans(t,phase)[i]
    return r["query"] if r["status"]=="search" else ""


@lru_cache(maxsize=None)
def routes(t,phase,i):
    a=base_routes(t,phase,i)
    r=phrase(t,phase,i)
    info=dict(a,ground=top(search(t,i,r)),ground_core=top(search(t,i,r,False)))
    z=view(t)
    assert all(valid(doc(k),PLACES[t],z["times"][i],z["end"][i]) for k in info.values() if k)
    return info


def choices(t,phase,i,stage):
    values=base_routes(t,phase,i) if stage=="early" else routes(t,phase,i)
    return tuple(sorted(set(values.values())-{""}))
