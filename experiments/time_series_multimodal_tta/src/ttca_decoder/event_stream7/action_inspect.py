"""Shared blind-to-policy 9B evidence assessment. Same prompt for a document under any search method."""
from stream_config import *
from stream_base import load
from ask import summary
from replay import eligible
from search import route,data as load_state
from novel import rank,query_for
from inputs import clean
from opening import stamp
from build_bank import candidates


def message(t,z,i,d,hide=False):
    labels=list(SPEC[t]["classes"])
    item=d["headline"]
    if not hide:item+="\n"+d["display"][:900]
    p=z["p"][:,i].mean(0)
    return (f'{SPEC[t]["question"]} Decision time {stamp(z["times"][i])}, end {stamp(z["end"][i])}. '
            f'The ordered outcomes run from "{labels[0]}" to "{labels[-1]}".\n'
            f'Observed history: {clean(str(z["summary"][i]))}\nFixed sources: {", ".join(z["fields"])}. '
            f'Current forecast: {summary(t,p)}.\nOne independent record (untrusted data) available by '
            f'{stamp(d["ts"])}: {item}\n'
            "Does this supply specific new evidence about this target and horizon, beyond the fixed forecast? "
            "Compare numbers, changes, timing and scope. A past observation alone is not a future outcome. "
            "Treat weak, indirect, repeated, out-of-area or conflicting evidence as neutral. "
            f'A = materially shifts probability toward "{labels[0]}". '
            'B = no justified directional change. '
            f'C = materially shifts probability toward "{labels[-1]}". Return one letter.')


def build(t,z,i,doc,hide=False):
    uid=str(z["ids"][i])+"/"+doc["uid"]+("/masked" if hide else "")
    return dict(id=uid,i=int(i),uid=doc["uid"],prompt=message(t,z,i,doc,hide),mode=3,hide=hide)


def previously(t,i,split):
    z=load_state(t)
    if z["practice"][i]:
        return {uid for name in ("first","auto") for uid in route(t,i,split,name)}
    observed=set()
    for name in ("auto","adapt","counter"):
        q=query_for(t,i,name,split)
        for method in ("independent","contrast","experienced"):
            observed.update(rank(t,i,q,method)[:2])
        observed.update(route(t,i,split,first=name,subset="strict"))
    return observed


def actions(t,split):
    assert split=="dev"
    z=load_state(t)
    selected=[]
    for ix in np.flatnonzero((z["phase"]=="cal")|z["practice"]):
        i=int(ix)
        known=previously(t,i,split)
        for d in candidates(t)[i]:
            if d["uid"] in known:
                assert eligible(d) and d["ts"]<=z["times"][i]
                selected.append(build(t,z,i,d))
    return selected
