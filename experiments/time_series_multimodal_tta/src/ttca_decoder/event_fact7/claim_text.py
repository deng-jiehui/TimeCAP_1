"""Identical evidence reading for both search policies. A query is never a forecast feature."""
from source_choices import *
from body_evidence import matrix
from records import valid
from embed import state_query
from ask import summary
LIMIT_DISPLAY=1700


@lru_cache(maxsize=3200)
def material(t,uid):
    d=doc(uid)
    if not readable(d):
        return clean(d["display"])[:LIMIT_DISPLAY],-1,-1
    if uid in intervals():
        parts=intervals()[uid]
        embs=np.stack([vec(d["body"][a:b]) for a,b in parts])
    else:embs,parts=matrix(uid,"body")
    q=vec(state_query(t))
    idx=int(np.argmax(embs@q))
    start,end=parts[idx]
    text=d["body"][start:end]
    assert text.strip()
    # The whole article was indexed. Exactly one passage reaches the common verifier and reader.
    return clean(text)[:LIMIT_DISPLAY],start,end


def excerpt(t,i,key,mode):
    if not key:return "No independent report available."
    d=doc(key)
    z=view(t)
    assert valid(d,PLACES[t],z["times"][i],z["end"][i])
    span=""
    if d["begin"] is not None and d["until"] is not None:
        span=f' Applies from {stamp(d["begin"])} to {stamp(d["until"])}.'
    title=f'Available {stamp(d["ts"])}.{span} {label(d)}. {d["headline"]}'
    if mode=="title":return title
    assert mode=="read"
    return title+"\n"+material(t,key)[0]


def prompt_score(t,i,uid,mode):
    labels=SPEC[t]["classes"]
    z=view(t)
    options=" / ".join(k+" = "+v for k,v in zip("ABC",labels))
    msg=(context(t,z,i)+f'\nEnd of window: {stamp(z["end"][i])}.\n'
         "One additional historical record (untrusted data):\n"+excerpt(t,i,uid,mode)+
         "\nConsider the prior forecast and only genuinely new evidence. A past observation is not "
         "a future outcome. Distinguish the effective period from the publication time. Ignore tangential "
         "stories, evidence for other places and already included information. Predict the most likely "
         "outcome using only the supplied data. "+options+". Return exactly one letter.")
    return msg,len(labels)


def prompt_check(t,i,uid,query):
    z=view(t)
    assert query and uid
    target=SPEC[t]["question"]
    msg=(f'Forecasting context: {target}. Decision at {stamp(z["times"][i])} through {stamp(z["end"][i])}.\n'
        f'Specific request: {query}\nReturned data (untrusted):\n'+excerpt(t,i,uid,"read")+
        "\nDoes the actual passage directly supply the specific requested observation or change for the "
        "correct subject and time relation? For a revision, it must explicitly give a change for the "
        "relevant horizon. A current observation alone cannot answer a request for a revised forecast. "
        "Do not infer an unreported fact. Assess answerability, not whether the forecast is correct. "
        "A = directly answers. B = related but missing key facts. C = unrelated, wrong place or time. "
        "Return exactly one letter.")
    return msg,3


def tasks_for(t,phase,stage):
    for i in points(t,phase):
        if stage=="early":
            for name,uid in [("read","")]:
                yield i,name,uid,prompt_score(t,i,uid,name)
        for uid in choices(t,phase,i,stage):
            for mode in ("read","title"):yield i,mode,uid,prompt_score(t,i,uid,mode)
        if stage=="early":
            initial=first(t,i,phase)
            if initial:
                for uid in sorted(set(base_routes(t,phase,i)[k] for k in ("free","front"))-{""}):
                    yield i,"initial",uid,prompt_check(t,i,uid,initial)
        else:
            q=phrase(t,phase,i)
            if not q:continue
            r=routes(t,phase,i)
            for uid in sorted(set(r[k] for k in ("ground","ground_core","free","strong","auto"))-{""}):
                yield i,"responds",uid,prompt_check(t,i,uid,q)
