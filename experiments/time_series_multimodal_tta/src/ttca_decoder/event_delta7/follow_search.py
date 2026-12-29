"""A free second query (or STOP) with an otherwise identical redacted control.

First decisions are greedy 9B commands already stored by the preceding study.
Only literal hour-unit syntax is normalized. The second command comes from the
same 9B, with the returned text, not from a list of two prewritten intentions.
No outcomes, training scores or other branches enter either prompt.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import monotonic
import re
import numpy as np
from events import find,Passage
from inference import Model
from queries import state,base_probability
from trajectories import Search,unique
from delta_config import (OUT,HISTORY,LOCK,PLAN,STAGES,TASKS,SPEC,sha,read,digest,utc,check,
                          old,checkpoint,seal,receipt,publish,matrix)

SLOTS=("first","follow","redacted","auto_first","auto_second")


def clean(s):
    return re.sub(r"^(FIND\s+\S+\s+\d{1,3})h(?=\s)",r"\1",s.strip(),flags=re.I)


def follow_prompt(context,menu,first,head,quote):
    return (context+"\nAvailable archives (code, minimum hours, count, description):\n"+menu+
            "\nYour first query: "+first+"\nResult: "+head+"\n"+quote+
            "\nYou have one final search. Identify what could falsify or qualify the first lead. "
            "Use concrete names or terms in it to check for a newer update, a different location, "
            "correction, direct consequence or contrary evidence. If the first search missed, widen it. "
            "If nothing useful is left choose STOP. Do not repeat the first request. "
            "Return only FIND <code or ANY> <integer hours 1-336, digits only> <2 to 8 keywords> "
            "or STOP. No explanation.")


def material(d,cut,i,sim):
    assert 0<cut-d["ts"]<=336*3600 and len(d["text"].split())<=148
    return Passage(d["uid"],d["issuer"],d["stream"],d["ts"],int(cut)-d["ts"],int(i),d["text"],float(sim))


def lookup(books,positions,cut,sim,cmd,skip):
    pool=[material(books.docs[j],cut,j,sim[j]) for j in positions]
    return find(pool,clean(cmd),skip)


def anchor(books,stage,t):
    x=old(stage,t)
    pools=books.pools(t,stage,x["times"])
    q=read(HISTORY/stage/"ask"/(t+".json"))
    assert q["pools"]==digest(pools)
    assert x["ids"].tolist()==q["ids"]
    with receipt(stage,t) as z:
        np.testing.assert_array_equal(z["ids"],x["ids"])
        states=[state(t,s,p) for s,p in zip(z["summary"],base_probability(z),strict=True)]
    sim=books.x@books.q[t][0]
    rows=[]
    requests=[]
    for i,(p,cut) in enumerate(zip(pools,x["times"],strict=True)):
        pos=unique(p,books.docs)
        assert len(pos)==x["count"][i]
        cmd=x["commands"][i,0]
        status=str(x["status"][i])
        idx=x["slots"][i,0]
        d=None if idx<0 else material(books.docs[idx],cut,idx,sim[idx])
        repaired=clean(cmd)!=cmd.strip()
        if repaired:
            assert status=="format"
            d,status=lookup(books,pos,cut,sim,cmd,None)
        if d is not None:
            assert d.token in pos and status=="hit"
        assert (d is not None)==(status=="hit")
        full=masked=-1
        if status not in ("empty","stop") and len(pos)>int(d is not None):
            header=d.header() if d else "No matching article ("+status+")."
            body=d.text if d else "[no article]"
            prompt=lambda v:follow_prompt(states[i],books.menu(p,cut),clean(cmd),header,v)
            full=len(requests)
            requests.append((prompt(body),0))
            masked=full
            if d:
                masked=len(requests)
                requests.append((prompt("[body withheld]"),0))
        rows.append((pos,d,status,repaired,full,masked))
    return x,rows,requests,sim


def generate(model,books,stage,t):
    now=monotonic()
    path,done=checkpoint(stage,t,"search")
    if done:
        assert read(path.with_suffix(".json"))["code"]==sha(Path(__file__))
        return
    x,rows,req,sim=anchor(books,stage,t)
    returned=model.run(stage+" "+t+" follow",req)
    n=len(x["ids"])
    doc=np.full((n,len(SLOTS)),-1,np.int32)
    doc[:,3:]=x["slots"][:,3:5]
    transcript=[]
    codes=[]
    for i,(pos,d,status,repaired,full,masked) in enumerate(rows):
        if d is not None:
            doc[i,0]=d.token
        details=[]
        labels=[status]
        seen={}
        for j,key in enumerate((full,masked),1):
            if key<0:
                details.append(None)
                labels.append("skipped")
                continue
            fp,raw=returned[key]
            if raw not in seen:
                seen[raw]=lookup(books,pos,x["times"][i],sim,raw,d)
            v,reply=seen[raw]
            if v is not None:
                doc[i,j]=v.token
                if d is not None:
                    a,b=books.docs[d.token],books.docs[v.token]
                    assert d.uid!=v.uid and a["textsha"]!=b["textsha"]
            labels.append(reply)
            details.append(dict(key=fp,command=raw,status=reply,normalized=clean(raw)))
        transcript.append(dict(id=str(x["ids"][i]),first=str(x["commands"][i,0]),status=status,
                                   repaired=repaired,full=details[0],masked=details[1]))
        codes.append(labels)
    log=publish(path.with_suffix(".commands.json"),transcript)
    arrays=dict(ids=x["ids"],times=x["times"],slots=doc,status=np.array(codes),count=x["count"])
    counts=[dict(Counter(row[j] for row in codes)) for j in range(3)]
    proof=sha(HISTORY/stage/"paths"/(t+".json"))
    seal(path,stage,t,arrays,__file__,source=proof,slots=SLOTS,commands=log,hardware=model.device,
         setup=sha(PLAN),counts=counts,seconds=monotonic()-now,requests=len(req))
    print(utc(),stage,t,"sealed",counts,"other document",int((doc[:,1]!=doc[:,2]).sum()),flush=True)


def main(args):
    check()
    todo=[(s,t) for s in args.stages for t in args.tasks if not checkpoint(s,t,"search")[1]]
    if not todo:
        print("all jobs already complete")
        return
    if any(s=="paper" for s,_ in todo):
        assert LOCK.is_file() and read(LOCK)["code"]["follow_search.py"]==sha(Path(__file__))
    books=Search()
    model=Model(OUT/f"follow_{args.physical}.sqlite",args.physical)
    try:
        for stage,t in todo:
            generate(model,books,stage,t)
    finally:
        model.close()


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("stages",choices=STAGES,nargs="+")
    p.add_argument("--physical",required=True,type=int,choices=(0,1))
    p.add_argument("--tasks",choices=TASKS,nargs="+",default=TASKS)
    main(p.parse_args())
