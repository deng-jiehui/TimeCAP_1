"""9B writes a retrieval lesson from earlier search outcomes. No evaluation labels."""
from stream_config import *
from stream_base import load
from replay import memory
from search import route,text
from ask import summary
from inputs import clean


def actions(t,split):
    assert split=="dev"
    z=load(t)
    cases=list(memory(t))
    prompt_rows=[]
    first=rows(t,"cal")[0]
    for j,label in enumerate(SPEC[t]["classes"]):
        same=[r for r in cases if z["p"][:,r["i"]].mean(0).argmax()==j]
        options=same if len(same)>=2 else cases
        pulls=[]
        for r in options:
            i=r["i"]
            assert r["end"]<int(z["times"][first])
            actual=route(t,i,"dev",first="first")
            for v in r["outcomes"]:
                pulls.append((v["uid"] in actual,r,v))
        records=[]
        seen=set()
        for scanned,sign in ((True,1),(True,-1),(False,1),(False,-1)):
            pool=[(r,x) for hit,r,x in pulls if hit==scanned and sign*x["reward"]>0 and x["uid"] not in seen]
            if not pool:continue
            r,x=max(pool,key=lambda p:sign*p[1]["reward"])
            d=text(x["uid"])
            seen.add(x["uid"])
            outcome=SPEC[t]["classes"][r["truth"]]
            records.append((f'Past query: {r["query"]}. '+("Retrieved" if scanned else "Missed")+
              f': {d["display"][:225]}. Estimated forecast before: {summary(t,x["before"])}; '
              f'after: {summary(t,x["after"])}. Realized class: {outcome}. '
              f'Probability score {"improved" if sign==1 else "worsened"}.'))
        prompt=(SPEC[t]["question"]+"\nA search policy is training on earlier resolved cases. "
            f"The forecast currently favors '{label}'. Matched historical interventions:\n"+
            "\n".join(records)+"\nIdentify one retrieval lesson: which independent fact should you search for, "
            "and under what condition might it mislead? These are examples, not universal rules. "
            "No claims of causation, outcomes, dates, invented names or numbers. One short sentence in English.")
        prompt_rows.append(dict(id=t+"-prior-"+str(j),i=j,prompt=prompt,examples=sorted(seen)))
    return prompt_rows
