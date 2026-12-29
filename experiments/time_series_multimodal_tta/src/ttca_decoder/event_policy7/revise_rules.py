"""Reflect on failed hypotheses. A post-feedback candidate is diagnostic only."""
from argparse import ArgumentParser
from time import monotonic
from pathlib import Path
import numpy as np
from inference import Model
from study_config import RUN,SPEC,sha,read,publish,utc
from trajectories import load
from effects import training

OPTIONS=["retain the ordinary evidence update",
         "ignore evidence if neither article supports a specific class",
         "ignore an isolated single article",
         "ignore evidence unless two reports support the same class",
         "ignore two directly conflicting reports",
         "ignore new claims only when all informative reports back the current leader",
         "ignore claims opposing the leader unless a second report agrees",
         "ignore evidence if the first article is neutral"]


def conditions(branch,state):
    # Per origin x branch x choice. No use of ID, dataset, publication names or target.
    c=state["evidence"].argmax(-1)
    k=branch["base"].shape[-1]
    p=branch["base"].argmax(-1)[:,None]
    rows=branch["slots"]
    a=c[:,[0,0,0,3]]
    b=c[:,[0,1,2,4]]
    valid=rows[:,[0,0,0,3]]>=0
    second=rows[:,[0,1,2,4]]>=0
    second[:,0]=False
    aa=(a!=k)&valid
    bb=(b!=k)&second
    aligned=aa&bb&(a==b)
    opp=(aa&(a!=p))|(bb&(b!=p))
    return np.stack([np.zeros_like(aa),valid&~aa&~bb,valid&~second,valid&~aligned,
                     aa&bb&(a!=b),(aa|bb)&~opp,opp&~aligned,valid&~aa],-1)


def run(physical):
    dst=RUN/"policy/revision"
    pending=[t for t in SPEC if not (dst/(t+".json")).exists()]
    if not pending:
        return
    dst.mkdir(exist_ok=True)
    model=Model(dst/"cache.sqlite",physical)
    labels=[model.tok.encode(chr(65+j),add_special_tokens=False) for j in range(len(OPTIONS))]
    assert all(len(c)==1 for c in labels)
    model.codes=[c[0] for c in labels]
    try:
        for t in pending:
            start=monotonic()
            b=load("policy",t,"branches")
            s=load("policy",t,"states")
            v=load("policy",t,"early_heads")
            original=read(RUN/"policy/rules"/(t+".json"))
            y=training(t,"policy")
            n=len(v["issued"])
            ix=v["paths"]
            opt=conditions(b,s)[-n:]
            opt=np.concatenate([opt,np.zeros((n,1,len(OPTIONS)),bool)],1)
            mask=opt[np.arange(n),ix]
            truth=np.eye(b["base"].shape[-1])[y[-n:]]
            loss=lambda p:.5*np.square(p-truth).sum(-1)
            improve=loss(v["before"])-loss(b["base"][-n:])
            info=[]
            for j,name in enumerate(OPTIONS):
                m=mask[:,:,j]
                info.append(dict(action=chr(65+j),condition=name,count=int(m.any(0).sum()),
                                 recovered=float((improve*m).mean()),better=int((m&(improve>0)).sum()),
                                 worse=int((m&(improve<0)).sum())))
            rows="\n".join(f'{r["action"]} {r["condition"]}. Unique triggers {r["count"]}, '
               f'average loss saved {r["recovered"]:.7f}, helps {r["better"]}, harms {r["worse"]}.'
               for r in info)
            prompt=(SPEC[t]["question"]+"\nYou are revising a forecasting strategy after real feedback. "
                 "An earlier lexical rule was not confirmed. Earlier response: "+original["answer"]+
                 "\nThis is a fresh list of executable evidence rules. The following feedback is from a "
                 "later historical training period. Positive savings mean ignoring those articles helped. "
                 "Do not overgeneralize small or mixed samples.\n"+rows+
                 "\nChoose one credible rule or A to avoid changes. Return only the action letter A-H.")
            key,p=model.run("revise "+t,[(prompt,len(OPTIONS))])[0]
            assert len(p)==len(OPTIONS)
            chosen=int(np.argmax(p))
            publish(dst/(t+".json"),dict(task=t,choice=chosen,rule=OPTIONS[chosen],options=info,
              training=n,reference=sha(RUN/"policy/rules"/(t+".json")),prompt=prompt,key=key,p=p,
              exploratory=True,hardware=model.device,code=sha(Path(__file__)),seconds=monotonic()-start,utc=utc()))
            print(t,chosen,OPTIONS[chosen],flush=True)
    finally:
        model.close()


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--physical",type=int,choices=(0,1),required=True)
    run(ap.parse_args().physical)
