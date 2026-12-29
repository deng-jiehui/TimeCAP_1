"""Information gap retrieval: downweight overlap with evidence already included in the forecast."""
from stream_config import *
from search import data,vec,query_for,formatted,text,semantic,lexical,match,auto,trust,state_query
from replay import eligible
from build_bank import candidates
from functools import lru_cache


def external(doc,known):
    # Treat any revision to an already supplied provider/field as a separate ablation.
    return not any(str(x)==doc["source"] or str(x).endswith(" "+doc["source"]) for x in known)


@lru_cache(maxsize=8000)
def rank(t,i,q,mode="contrast",subset="events",seen=""):
    if not q:return ()
    z=data(t)
    known=z["fields"]
    pool=[d for d in candidates(t)[i] if d["uid"]!=seen and eligible(d,subset) and external(d,known)]
    if not pool:return ()
    # Cancel the shared historical context component and rank only the specific search need.
    order=match(t,i,q,subset,"hybrid",seen)
    if mode=="independent":
        return tuple(k for k in order if external(text(k),known))
    ref=vec(state_query(t))
    query=vec(formatted(q))
    residual=query-(query@ref)*ref
    if np.linalg.norm(residual)>1.e-5:residual/=np.linalg.norm(residual)
    age=np.array([(int(z["times"][i])-d["ts"])/DAY for d in pool])
    mat=np.stack([vec(semantic(d)) for d in pool])
    lexical_match=lexical(q,pool)
    scores=.5*mat@(query+residual)+.2*lexical_match-.04*np.log1p(age)
    if mode=="experienced":
        skill=trust(t,i)
        scores+=.2*np.tanh([skill.get(d["source"],0) for d in pool])
    elif mode!="contrast":raise ValueError(mode)
    return tuple(v["uid"] for _,v in sorted(zip(scores,pool),
                  key=lambda x:(round(float(x[0]),7),x[1]["ts"],x[1]["content"]),reverse=True))


def fresh(t,i,split):
    result={}
    for mode in ("independent","contrast","experienced"):
        for name in ("auto","adapt"):
            q=query_for(t,i,name,split)
            hits=rank(t,i,q,mode)
            result[mode+"_"+name]=hits[:2]
            result[mode+"_one_"+name]=hits[:1]
    return result


if __name__=="__main__":
    from calibrate import run
    run("fresh",[fresh])
