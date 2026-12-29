"""Search conditioned on a forecast gap, previously resolved examples and a self-written lesson."""
from stream_config import *
from act import cached
from stream_base import load
from ask import STATE,summary
from search import training_example,text
from inputs import clean


def needs(t,z,i,rule,state):
    p=z["p"][:,i].mean(0)
    visible=state["states"][str(i)]["prior"]
    prior=", ".join([label+" "+summary(t,np.array(probs)) for label,probs in
                            zip(("history","history plus A","history plus B"),visible,strict=True)])
    retrieved=training_example(t,z,i)
    cases=[]
    for r,item in retrieved:
        assert r["end"]<z["times"][i]
        prefix="Helpful" if item["reward"]>0 else "Harmful"
        cases.append(prefix+" in a resolved practice case: "+text(item["uid"])["headline"][:130])
    return (SPEC[t]["question"]+f'\nHistory: {clean(str(z["summary"][i]))}'
           +f'\nForecast with both regular inputs: {summary(t,p)}. Comparison: {prior}.'
           +"\nEarlier training lesson, not current facts: "+clean(rule)
           +"\n"+"\n".join(cases)+
           "\nGiven the present trend and any disagreement, search the as-of archive for the observable "
           "precursor that could overturn the forecast. Prefer concrete independent changes, locations and "
           "driver terms likely to occur in a news report, special observation or revised release. "
           "Choose your own words. Do not assume past events recur. Do not name the information source, "
           "a specific date, an invented incident or a prior example. Output only a short English search query.")


def actions(t,split):
    z=load(t)
    state=read(STATE/(t+".json"))
    rules=cached("rule","dev",t)
    entries=[]
    for i in rows(t,"cal" if split=="dev" else "review"):
        j=int(z["p"][:,i].mean(0).argmax())
        msg=needs(t,z,int(i),rules[j]["raw"],state)
        entries.append(dict(id=str(z["ids"][i]),i=int(i),prompt=msg,rule=rules[j]["cache"]))
    return entries
