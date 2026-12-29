"""Only the agent can promote a trigger to a hypothesis. Later observations can reject it."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import monotonic
import re
import numpy as np
from study_config import RUN,SPEC,SEED,CLOCK,read,sha,publish,utc,digest
from trajectories import load
from effects import training,update,centered
from inference import Model
from check_base import receipt
from scores import time_blocks

STOP=set("with from this that there their has been while news into near will today than over however "
         "some which were what have other these they about more could under during through "
         "including after most also then expected such only http https www said report reports issued".split())


def terms(text):
    return set(re.findall(r"\b[a-z]{4,}\b",text.lower()))-STOP


def features(z,state,docs,j):
    labels=state["evidence"][:,j].argmax(1)
    base=z["base"].argmax(1)
    k=z["base"].shape[-1]
    rows=[]
    for i,pos in enumerate(z["slots"][:,j]):
        features=set()
        if pos>=0:
            features.update("word="+s for s in terms(docs[pos]["text"]))
            features.add("type="+docs[pos]["stream"])
            if labels[i]==k:
                features.add("reading=neutral")
            else:
                features.add("reading="+chr(65+labels[i]))
                features.add("reading=agrees" if base[i]==labels[i] else "reading=opposes")
        rows.append(features)
    return rows


def hypothesis_inputs(t,z,features,y,docs):
    # One full origin separates induction from challenge. Do not aggregate later outcomes.
    idx=len(y)*3//5
    y=y[:idx]
    p=z["prob"][:idx,0]
    k=p.shape[-1]
    truth=np.eye(k)[y]
    before=.5*np.square(z["base"][:idx]-truth).sum(1)
    gain=before-.5*np.square(p-truth).sum(1)
    counts=Counter(w for row in features[:idx] for w in row)
    choices=[]
    seen=set()
    for trigger,n in sorted(counts.items()):
        if n<2:
            continue
        mask=np.array([trigger in row for row in features[:idx]])
        if tuple(mask) in seen:
            continue
        seen.add(tuple(mask))
        residual=(truth[mask]-p[mask]).sum(0)
        delta=centered((residual/(n+8.))/np.maximum(.1,p[mask].mean(0)))
        top=int(delta.argmax())
        choices.append(dict(trigger=trigger,n=n,support=int(sum(y[mask]==top)),
                       effects=delta.clip(-1,1).tolist(),label=chr(65+top),
                       loss_reduced=float(gain[mask].mean()),strength=float(np.linalg.norm(residual)/np.sqrt(n+8))))
    choices.sort(key=lambda a:(-a["strength"],a["trigger"]))
    choices=choices[:16]
    menu=[]
    for i,v in enumerate(choices):
        menu.append(f'R{i+1} {v["trigger"]} count={v["n"]} raise={v["label"]} '
            f'observed={v["support"]}/{v["n"]} average prior error reduction={v["loss_reduced"]:.4f}')
    cases=[]
    for m in (gain.argmax(),gain.argmin()):
        j=z["slots"][m,0]
        if j>=0:
            cases.append(f'Outcome {chr(65+y[m])}, error reduction {gain[m]:.4f}: '+docs[j]["text"][:220])
    labels=" | ".join(chr(65+j)+"="+s for j,s in enumerate(SPEC[t]["classes"]))
    prompt=(SPEC[t]["question"]+"\n"+labels+"\nTraining examples where evidence helped or hurt:\n"+
           "\n".join(cases)+"\nPotential repeatable conditions with residual forecast errors:\n"+
           "\n".join(menu)+"\nThink of a falsifiable predictive rule. Pick the most defensible condition "
           "and proposed correction, taking counterexamples into account. Do not invent a condition. "
           "Reply R<number> followed by one concise IF ... THEN ... UNLESS ... sentence with an exception "
           "to investigate. Reply NONE if no meaningful rule.")
    return idx,choices,prompt


def propose(m,t,z,rows,y,docs):
    start=monotonic()
    dst=RUN/"policy/rules"/(t+"_proposal.json")
    if dst.exists():
        return read(dst)
    cut,candidates,prompt=hypothesis_inputs(t,z,rows,y,docs)
    if candidates:
        key,raw=m.run("hypothesis "+t,[(prompt,0)])[0]
    else:
        key,raw=None,"NONE"
    match=re.match(r"^\s*R\s*(\d+)\b",raw)
    which=int(match[1])-1 if match else -1
    rule=candidates[which] if 0<=which<len(candidates) else None
    with receipt("policy",t) as r:
        seal=int(r["reveal"][cut-1])
        assert seal<int(r["times"][cut+1])
    # Only the selected trigger and its pre-defined vector can be executed.
    note=dict(key=key,answer=raw,rule=rule,cut=cut,proposed_at=seal,excluded=1,candidates=candidates,
              prompt=prompt,code=sha(Path(__file__)),branches=sha(RUN/"policy/branches"/(t+".json")),
              utc=utc(),seconds=monotonic()-start,hardware=m.device)
    publish(dst,note)
    return note


def challenge(t,z,rows,y,v):
    rule=v["rule"]
    if not rule:
        return dict(approved=False,reason="none_or_parse",n=0)
    with receipt("policy",t) as r:
        start=v["cut"]+1
        assert r["times"][start]>v["proposed_at"]
        dates=r["dates"][start:].tolist()
        release=int(r["reveal"][-1])
    p=z["prob"][start:,0]
    mask=np.array([rule["trigger"] in r for r in rows[start:]])
    candidate=update(p,mask[:,None]*np.array(rule["effects"]))
    truth=np.eye(p.shape[-1])[y[start:]]
    gain=.5*((p-truth)**2-(candidate-truth)**2).sum(1)
    checks=[]
    for b in (4,8,16):
        w=time_blocks({t:dates},{t:CLOCK[t]},b,20000)[t][1:]
        estimate=w@gain/len(gain)
        low,hi=np.quantile(estimate,[.025/len(SPEC),1-.025/len(SPEC)])
        checks.append(dict(block=b,low=float(low),high=float(hi),
                           nonempty=int(np.unique(np.flatnonzero(mask)//b).size)))
    eligible=t in read(RUN/"screen.json")["eligible"]
    support=all(c["nonempty"]>=2 for c in checks)
    positive=all(c["low"]>0 for c in checks)
    approved=bool(eligible and support and positive)
    why=("negative_control" if not eligible else "insufficient_blocks" if not support else
         "not_confirmed" if not positive else "passes")
    return dict(approved=approved,reason=why,n=int(mask.sum()),held=len(gain),helps=int(sum(gain>0)),
                harms=int(sum(gain<0)),mean=float(gain.mean()),intervals=checks,release=release,
                first=dates[0],last=dates[-1])


def main(physical):
    root=RUN/"policy/rules"
    if all((root/(t+".json")).exists() for t in SPEC):
        return
    assert all((RUN/"policy/branches"/(t+".json")).exists() for t in SPEC)
    docs=read(RUN/"index/docs.json")
    root.mkdir(exist_ok=True)
    model=Model(root/"cache.sqlite",physical)
    try:
        for t in SPEC:
            final=root/(t+".json")
            if final.exists():
                continue
            z=load("policy",t,"branches")
            state=load("policy",t,"states")
            y=training(t,"policy")
            rows=features(z,state,docs,0)
            v=propose(model,t,z,rows,y,docs)
            result=challenge(t,z,rows,y,v)
            publish(final,dict(proposal=sha(root/(t+"_proposal.json")),answer=v["answer"],rule=v["rule"],
                               validation=result,code=sha(Path(__file__)),utc=utc()))
            print(t,v["answer"][:148],result["reason"],result["n"],flush=True)
    finally:
        model.close()


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--physical",type=int,choices=(0,1),required=True)
    main(ap.parse_args().physical)
