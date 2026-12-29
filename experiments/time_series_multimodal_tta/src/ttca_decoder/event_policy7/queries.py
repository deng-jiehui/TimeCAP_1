"""Generate per-origin event queries. No outcomes, free text search or stop."""
from argparse import ArgumentParser
from collections import Counter
from math import ceil
from pathlib import Path
from time import monotonic
import re
import numpy as np
from study_config import RUN, SOURCE, SPEC, FITS, load_config, read, sha, utc, digest, publish
from inference import Model
from events import topic, STREAMS
from check_base import receipt


def base_probability(z):
    return z["base"] if "base" in z else z["discovered"].mean(0)


class Books:
    def __init__(self):
        path=RUN/"index"
        manifest=read(path/"complete.json")
        assert all(sha(path/k)==v for k,v in manifest["files"].items())
        self.docs=read(path/"docs.json")
        self.views=read(path/"views.json")
        names=read(RUN/"discovery.json")
        self.names=names["publishers"]
        self.agent=names["agent"]
        self.topics=read(SOURCE/"subjects/complete.json")["vocabulary"]
        self.scope={}
        for k,txt in self.names.items():
            m=re.fullmatch(r"NWS (.+?) [A-Z]{2} Local storm report",txt)
            if m:
                self.scope[k]=m[1].casefold()

    def pools(self,t,stage,times):
        question=SPEC[t]["question"]
        use="fit" if stage=="policy" else stage
        view=self.views[use+"/"+t]
        start=FITS[t]["policy_start"] if stage=="policy" else 0
        np.testing.assert_array_equal(view["times"][start:],times)
        place={p for p in self.scope.values() if p in question.casefold()}
        terms=frozenset(self.topics[question]["terms"])
        # An agent's first catalog proposals can expand the lexical index, never
        # a per-task fixed publisher list. The same rule applies to all controls.
        cue=set(re.findall("[a-z]{5,}",self.agent[t]["needs"][2].lower()))
        cue-=set("current future update official localized unexpected measurable variables event forecast next session".split())
        relevant={}
        pools=[]
        for cut,group in zip(times,view["positions"][start:],strict=True):
            out=[]
            for j in group:
                q=self.docs[j]
                code=q["issuer"]
                assert q["stream"] in STREAMS and 0<cut-q["ts"]<=336*3600
                if place and code in self.scope and self.scope[code] not in place:
                    continue
                if j not in relevant:
                    relevant[j]=topic(q["text"],terms|cue)
                if relevant[j]:
                    out.append(j)
            pools.append(out)
        return pools

    def menu(self,pool,cut):
        docs=[self.docs[j] for j in pool]
        count=Counter(q["issuer"] for q in docs)
        lines=[]
        for name,n in sorted(count.items()):
            age=ceil((int(cut)-max(q["ts"] for q in docs if q["issuer"]==name))/3600)
            lines.append(f"{name} {age}h {n} articles {self.names[name]}")
        return "\n".join(lines)


def state(t,summary,p):
    task=SPEC[t]
    values=" | ".join(f"{k} {v:.3f}" for k,v in zip(task["classes"],p,strict=True))
    return f'{task["question"]}\nObserved history summary: {summary}\nPre-event probabilities: {values}'


def first_prompt(s,menu):
    return (s+"\nAvailable public event archives (code, minimum lookback hours, count, description):\n"+menu+
            "\nWhat new evidence could change the forecast after accounting for the current probabilities? "
            "Search for a specific event, update or contrary evidence. Do not request routine forecasts. "
            "Choose the code, lookback in hours (at least the listed minimum) and keywords yourself. "
            "Only return FIND <code or ANY> <integer 1-336> <2 to 8 English event keywords> or STOP. "
            "Example: FIND ANY 72 launch delay repair. No explanation.")


def run(stage,physical,tasks):
    start=monotonic()
    load_config()
    assert sha(RUN/"screen.csv")==read(RUN/"screen.json")["table"]
    if stage=="paper":
        assert (RUN/"lock.json").exists()
    dest=RUN/stage/"ask"
    dest.mkdir(exist_ok=True,parents=True)
    tasks=[t for t in tasks if not (dest/(t+".json")).exists()]
    if not tasks:
        print("cache complete")
        return
    books=Books()
    model=Model(dest/f"gpu{physical}.sqlite",physical)
    try:
        for t in tasks:
            tick=monotonic()
            with receipt(stage,t) as z:
                times=z["times"]
                pools=books.pools(t,stage,times)
                ids=z["ids"].tolist()
                todo=[]
                ix=[]
                for i,(p,h,cut,pool) in enumerate(zip(base_probability(z),z["summary"],times,pools,strict=True)):
                    if pool:
                        todo.append((first_prompt(state(t,h,p),books.menu(pool,cut)),0))
                        ix.append(i)
            answers=[None]*len(ids)
            for i,(key,text) in zip(ix,model.run(stage+" "+t,todo),strict=True):
                answers[i]=dict(key=key,query=text)
            note=dict(stage=stage,task=t,ids=ids,times=times.tolist(),answers=answers,
                      pools=digest(pools),empty=len(ids)-len(todo),
                      source=sha(RUN/"discovery.json"),index=sha(RUN/"index/complete.json"),
                      input=sha(RUN/stage/"background"/(t+".npz")),
                      code=sha(Path(__file__)),physical=physical,hardware=model.device,
                      seconds=monotonic()-tick,utc=utc())
            publish(dest/(t+".json"),note)
            print("saved",stage,t,len(ids),note["empty"],round(monotonic()-start,1),flush=True)
    finally:
        model.close()


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("stage",choices=("policy","cal","paper"))
    p.add_argument("--physical",type=int,choices=(0,1),required=True)
    p.add_argument("--tasks",choices=list(SPEC),nargs="+",default=list(SPEC))
    a=p.parse_args()
    run(a.stage,a.physical,a.tasks)
