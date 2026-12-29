"""Freeze two-access alternatives. Search has no access to target labels."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import monotonic
import numpy as np
from events import find, Passage
from study_config import RUN, SPEC, FITS, read, sha, digest, save_npz, publish, utc
from queries import Books
from check_base import receipt

SLOTS=["first","detail","challenge","auto1","auto2"]


def load(stage,t,kind="paths"):
    p=RUN/stage/kind/(t+".npz")
    note=read(p.with_suffix(".json"))
    assert sha(p)==note["data"]
    with np.load(p,allow_pickle=False) as z:
        return dict(z)


def unique(pool,docs):
    # Exclude multiple representations of a single event; keep its latest public rendition.
    result=[]
    seen=set()
    for j in sorted(pool,key=lambda j:(-docs[j]["ts"],j)):
        d=docs[j]
        keys={("uid",d["uid"]),("text",d["textsha"])}
        if not seen.isdisjoint(keys):
            continue
        seen.update(keys)
        result.append(j)
    return result


class Search(Books):
    def __init__(self):
        super().__init__()
        p=RUN/"features/vectors.npz"
        assert sha(p)==read(p.with_name("complete.json"))["data"]
        with np.load(p,allow_pickle=False) as z:
            self.x=z["docs"]
            self.q=dict(zip(z["tasks"],z["questions"],strict=True))

    def build(self,stage,t):
        start=monotonic()
        f=RUN/stage/"paths"/(t+".npz")
        if f.with_suffix(".json").exists():
            assert read(f.with_suffix(".json"))["code"]==sha(Path(__file__))
            load(stage,t)
            return
        if stage=="pilot":
            full_times=self.views["fit/"+t]["times"]
            n=FITS[t]["fit_reader"]
            times=full_times[:n]
            pools=self.pools(t,"fit",np.asarray(full_times))[:n]
            ids=list(range(n))
            asks=[None]*n
            summaries=[""]*n
            src=None
        else:
            path=RUN/stage/"ask"/(t+".json")
            if not path.exists():
                print("pending",stage,t)
                return
            src=sha(path)
            note=read(path)
            assert note["index"]==sha(RUN/"index/complete.json")
            assert note["input"]==sha(RUN/stage/"background"/(t+".npz"))
            with receipt(stage,t) as z:
                times=z["times"].tolist()
                ids=z["ids"].tolist()
                summaries=z["summary"]
            assert ids==note["ids"] and times==note["times"]
            pools=self.pools(t,stage,np.array(times))
            assert digest(pools)==note["pools"]
            asks=note["answers"]
            n=len(ids)
        out=np.full((n,5),-1,dtype=np.int32)
        valid=np.zeros(n,int)
        commands=[]
        status=[]
        sims=self.x@self.q[t][[0,3,4]].T
        needs=self.agent[t]["needs"]
        question=SPEC[t]["question"]
        for i,(pool,cut,a,summary) in enumerate(zip(pools,times,asks,summaries,strict=True)):
            rows=unique(pool,self.docs)
            valid[i]=len(rows)
            def lookup(order,cmd,previous=None):
                options=[]
                for j in rows:
                    d=self.docs[j]
                    assert 0<cut-d["ts"]<=336*3600 and len(d["text"].split())<=148
                    options.append(Passage(d["uid"],d["issuer"],d["stream"],d["ts"],cut-d["ts"],
                                           j,d["text"],float(sims[j,order])))
                return find(options,cmd,previous)
            auto=f"FIND ANY 336 {question} {summary}"
            first=None if a is None else a["query"]
            if stage=="pilot":
                first="FIND ANY 336 "+needs[2]
            r,s=lookup(0,first)
            detail="FIND ANY 336 "+needs[2]
            challenge="FIND ANY 336 "+needs[3]
            commands.append([first or "",detail,challenge,auto])
            status.append(s)
            if r is not None:
                out[i,0]=r.token
                for k,cmd in enumerate((detail,challenge),1):
                    v,_=lookup(k,cmd,r)
                    if v is not None:
                        out[i,k]=v.token
            r,_=lookup(0,auto)
            if r is not None:
                out[i,3]=r.token
                v,_=lookup(0,auto,r)
                if v is not None:
                    out[i,4]=v.token
        for a,b in ((0,1),(0,2),(3,4)):
            assert np.all((out[:,b]<0) | ((out[:,a]>=0)&(out[:,a]!=out[:,b])))
        data=save_npz(f,ids=ids,times=times,slots=out,count=valid,commands=commands,status=status)
        info=dict(stage=stage,task=t,slots=SLOTS,data=data,n=n,counts=dict(Counter(status)),
                  possible=int((out[:,1]>=0).sum()),different=int((out[:,1]!=out[:,2]).sum()),
                  index=sha(RUN/"index/complete.json"),features=sha(RUN/"features/complete.json"),ask=src,
                  seconds=monotonic()-start,utc=utc(),code=sha(Path(__file__)))
        publish(f.with_suffix(".json"),info)
        print(stage,t,info["counts"],info["possible"],info["different"],round(info["seconds"],2),flush=True)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stages",nargs="+",choices=["pilot","policy","cal","paper"])
    ap.add_argument("--tasks",nargs="+",choices=list(SPEC),default=list(SPEC))
    a=ap.parse_args()
    s=Search()
    for stage in a.stages:
        for t in a.tasks:
            s.build(stage,t)
