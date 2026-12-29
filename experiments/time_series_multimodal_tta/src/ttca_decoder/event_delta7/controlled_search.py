"""Policy replay under an identical fixed prior for every arm.

Two targeted strings were written by 9B before it saw any outcomes or catalog.
Every origin is a new 9B decision. Additional documents saved for counterfactual
replay are inaccessible when the language agent plans either step.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
from math import ceil
import numpy as np
from inference import Model
from observations import Hidden,citation
from queries import state
from trajectories import Search,unique
from events import find
from follow_search import material
from select_base import verified
from delta_config import (OUT,HISTORY,PLAN,STAGES,TASKS,LOCK,SPEC,check,read,sha,seal,utc,checkpoint,
                          matrix,receipt,digest,old,publish)

SLOTS=("first","follow","redacted","auto_first","auto_second","same_first_auto",
       "direct","counter","fresh","second_direct","second_counter","second_fresh")


def menu1(context,index,needs):
    return (context+"\nAvailable public archives (age of newest issue and count):\n"+index+
       "\nWhich search will best uncover a new event that changes the odds? Choose where to look first "
       "without seeing any documents. Use your previously drafted search strings if appropriate. "
       "All searches respect the same two-week public time limit.\nA "+needs[0]+"\nB "+needs[1]+
       "\nC Restrict the event search to the newest issue period.\nD Broad search using the question "
       "and observed summary.\nReturn one letter.")


def menu2(context,index,needs,choice,head,text):
    return (context+"\nPublic archives:\n"+index+"\nFirst search: "+choice+"\nFirst result: "+
       head+"\n"+text+"\nWhich action now best reduces forecast error? Prefer checking for a contradiction "
       "or new supporting detail. Only one other distinct report is allowed."
       "\nA Stop, if another read will not help.\nB "+needs[0]+"\nC "+needs[1]+
       "\nD Check the latest other issue for a new development.\nReturn one letter.")


def fetch(books,ix,cut,sim,needs,auto,first=None):
    valid=[j for j in ix if first is None or j!=first.token]
    if not valid:
        return [-1]*4
    short=max(1,ceil(min(int(cut)-books.docs[j]["ts"] for j in valid)/3600))
    out=[]
    for z,cmd in [(0,"FIND ANY 336 "+needs[0]),(1,"FIND ANY 336 "+needs[1]),
                  (0,"FIND ANY "+str(short)+" "+needs[0]),(2,"FIND ANY 336 "+auto)]:
        pool=[material(books.docs[j],cut,j,sim[j,z]) for j in ix]
        d,status=find(pool,cmd,first)
        assert status=="hit" and d.token in valid
        out.append(d.token)
    return out


def encode(encoder,label,requests,rows,n):
    h=np.zeros((n,encoder.width),np.float16)
    scores=np.zeros((n,4),np.float32)
    x,l,info=encoder.encode(label,requests,True)
    h[rows]=x
    scores[rows]=l
    assert np.isfinite(h).all()
    return h,scores,info


def build(stage,t,books,encoder):
    path,done=checkpoint(stage,t,"controlled")
    if done:
        assert read(path.with_suffix(".json"))["code"]==sha(Path(__file__))
        return
    start=monotonic()
    bg=matrix(stage,t,"background")
    assert bg["arms"][0]=="semantic"
    base=bg["p"][0].mean(0)
    needs=books.agent[t]["needs"][2:4]
    sim=books.x@books.q[t][[3,4,0]].T
    with receipt(stage,t) as z:
        np.testing.assert_array_equal(z["ids"],bg["ids"])
        texts=z["summary"]
    n=len(base)
    pools=books.pools(t,stage,bg["times"])
    assert digest(pools)==read(HISTORY/stage/"ask"/(t+".json"))["pools"]
    groups=[unique(p,books.docs) for p in pools]
    active=[i for i,r in enumerate(groups) if r]
    contexts=[state(t,tx,p) for tx,p in zip(texts,base,strict=True)]
    menus=[books.menu(p,c) for p,c in zip(pools,bg["times"],strict=True)]
    q=[menu1(contexts[i],menus[i],needs) for i in active]
    h,l,a=encode(encoder,f"{stage}/{t}/first",q,active,n)
    first=np.full(n,-1,int)
    first[active]=np.argmax(l[active],axis=1)
    slots=np.full((n,len(SLOTS)),-1,np.int32)
    follow=[]
    qs=[[],[]]
    for i in active:
        cut=bg["times"][i]
        r=groups[i]
        auto=SPEC[t]["question"]+" "+texts[i]
        targets=fetch(books,r,cut,sim,needs,auto)
        slots[i,6:9]=targets[:3]
        slots[i,3]=targets[-1]
        slots[i,0]=j=targets[first[i]]
        if len(r)==1:
            continue
        lead=material(books.docs[j],cut,j,sim[j,2])
        opts=fetch(books,r,cut,sim,needs,auto,lead)
        slots[i,9:12]=opts[:3]
        slots[i,5]=opts[-1]
        if j==targets[-1]:
            slots[i,4]=opts[-1]
        else:
            entry=material(books.docs[targets[-1]],cut,targets[-1],sim[targets[-1],2])
            slots[i,4]=fetch(books,r,cut,sim,needs,auto,entry)[-1]
        command=(*needs,"latest period "+needs[0],"broad summary search")[first[i]]
        for arr,content in zip(qs,(lead.text,"[body withheld]"),strict=True):
            arr.append(menu2(contexts[i],menus[i],needs,command,lead.header(),content))
        follow.append(i)
    # Recompute only the automatic retrieval keys, verify equality to the original automatic baseline.
    np.testing.assert_array_equal(slots[:,3:5],old(stage,t)["slots"][:,3:5])
    hs,log,meta=[h],[l],[a]
    for j,text in enumerate(qs):
        h,l,info=encode(encoder,f"{stage}/{t}/follow{j}",text,follow,n)
        # Store the proposed document even for a proposed STOP. The action head can stop without
        # reading this counterfactual, using only the pre-read state. It is never fed to the next action.
        chosen=l[follow,1:].argmax(-1)
        slots[follow,1+j]=slots[follow,9+chosen]
        hs.append(h)
        log.append(l)
        meta.append(info)
    f=np.array([len(r) for r in groups])
    assert np.all((slots[:,0]>=0)==(f>0)) and np.all((slots[:,1]>=0)==(f>=2))
    assert np.all(slots[follow,0]!=slots[follow,1]) and np.all(slots[follow,0]!=slots[follow,2])
    arrays=dict(ids=bg["ids"],times=bg["times"],slots=slots,count=f,hidden=np.stack(hs),
                logits=np.stack(log),first=first,prior=base)
    seal(path,stage,t,arrays,__file__,setup=sha(PLAN),source=sha(OUT/stage/"background"/(t+".json")),
         prompts=meta,needs=needs,slots=SLOTS,hardware=encoder.model.device,seconds=monotonic()-start,
         pools=digest(pools),prior="semantic")
    print(utc(),stage,t,"matched",len(active),"possible second",len(follow),
          "different if redacted",int((slots[:,1]!=slots[:,2]).sum()),flush=True)


def main(args):
    check()
    choice=verified()
    assert all(v["background"]=="semantic" for v in choice["release"].values())
    todo=[(s,t) for s in args.stages for t in args.tasks
          if not checkpoint(s,t,"controlled")[1] or not checkpoint(s,t,"impact")[1]
          or (s=="policy" and not (OUT/"policy/rules"/(t+".json")).exists())]
    if not todo:
        return
    if any(s=="paper" for s,_ in todo):
        for name in ("controlled_search.py","impact.py"):
            assert read(LOCK)["code"][name]==sha(Path(__file__).with_name(name))
    from impact import read_docs,reflect
    books=Search()
    cache=OUT/"strict_cache"
    cache.mkdir(exist_ok=True,parents=True)
    m=Model(OUT/f"strict_{args.physical}.sqlite",args.physical)
    try:
        enc=Hidden(m,cache)
        for s,t in todo:
            build(s,t,books,enc)
            read_docs(s,t,books.docs,enc)
            if s=="policy":
                reflect(t,m)
    finally:
        m.close()


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("stages",choices=STAGES,nargs="+")
    p.add_argument("--physical",required=True,type=int,choices=(0,1))
    p.add_argument("--tasks",choices=TASKS,nargs="+",default=TASKS)
    main(p.parse_args())
