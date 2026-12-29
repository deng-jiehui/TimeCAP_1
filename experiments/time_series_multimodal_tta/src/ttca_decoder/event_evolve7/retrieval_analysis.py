"""Audit retrieval and forecast effects separately. Always preserve assigned observations and paired seeds."""
from retrieval_eval import *
from clock_query import markers
import fact_scores as fs

CODES=("regular","updated","stop","invalid","no_hit","disabled","masked_text","masked_record",
       "not_answered","no_excerpt","identical")


def summary(out,s,groups,truth,draws):
    with patch.multiple(fs,ARMS=tuple(names(s)),MAIN=primary(s),COMPARE=paired(s),SCOPE=scope()):
        fs.aggregate(out,groups,truth,draws)


def same(a,b):return surface(a).casefold()==surface(b).casefold()


def query_log(rows,values):
    records=[]
    for r in rows:
        x=info(r,values)
        key=r["uid"]
        mark=markers(r["query"],r["cut"])
        status=r["status"]
        assert status in ("search","invalid","stop")
        assert not key or r["published"]<=r["cut"]
        records.append({k:v for k,v in r.items()if k!="keys"}|x|mark|
          dict(available_count=len(all_keys(r["task"],r["stage"],r["i"])),
           blank=int(not r["query"]),read=int(bool(key)),no_hit=int(bool(status=="search"and not key)),
           url=full(key)["url"]if key else "",title=full(key)["headline"]if key else ""))
    return records


def contributions(out,t,s,grp,rows,truth):
    specs=names(s)
    arms=list(specs)
    p,docs,act,reason=grp["p"],grp["docs"],grp["pred"],grp["replies"]
    n=len(truth)
    votes=np.stack([vote(a,p.shape[-1])for a in act])
    assert len(set(grp["ids"]))==n and set(reason.ravel())<=set(CODES)
    for a,name in enumerate(arms):
        baseline=arms.index("regular_balanced" if name.endswith("_balanced")else "regular")
        changed=(p[a]!=p[baseline]).any(axis=2)
        read_=docs[a]!=""
        assert (changed<=read_).all()
        assert ((act[a]!=act[baseline])<=changed).all()
        text=np.array([[bool(k) and readable(full(k)) for k in order]for order in docs[a]])
        counts={f"reason_{k}":int((reason[a]==k).sum()) for k in CODES}
        out["audit"].append(dict(task=t,arm=name,n=n,assigned=int(changed.size),missing=0,
             read=int(read_.sum()),news=int(text.sum()),records=int((read_&~text).sum()),
             news_moved=int((text&changed).sum()),read_no_effect=int((read_&~changed).sum()),
             probability=int(changed.sum()),any_probability=int(changed.any(0).sum()),
             exact_fallback=int((~changed).sum()),all_fallback=int((~changed.any(0)).sum()),
             seed_changes=int((act[a]!=act[baseline]).sum()),vote_changes=int((votes[a]!=votes[baseline]).sum()),
             **counts,**correct_test(votes[a]==truth,votes[baseline]==truth)))
        for j,item in enumerate(grp["ids"]):
            out["effects"].append(dict(task=t,id=item,date=grp["dates"][j],cut=grp["times"][j],
                 arm=name,baseline=arms[baseline],original=votes[baseline,j],vote=votes[a,j],
                 prior=p[baseline,:,j].mean(0).tolist(),posterior=p[a,:,j].mean(0).tolist(),
                 assigned=len(SEEDS),read=int(read_[:,j].sum()),news=int(text[:,j].sum()),
                 changed=int(changed[:,j].sum()),seeds=int((act[a,:,j]!=act[baseline,:,j]).sum()),
                 corrected=int(votes[a,j]==truth[j])-int(votes[baseline,j]==truth[j])))
    for i in range(n):
        out["matched"].append(dict(task=t,id=grp["ids"][i],date=grp["dates"][i],
                        arms=len(arms),**{"vote_"+k:int(votes[a,i])for a,k in enumerate(arms)}))
        for b,seed in enumerate(SEEDS):
            old=rows[t,i,BASIC]
            auto_=rows[t,i,"auto"]
            for route in routes(s):
                new=rows[t,i,series(route,seed)]
                a=arms.index(route)
                origin=rows[t,i,series(FIXED,seed)] if s=="later" else old
                path=slice(b,b+1)
                res=dict(task=t,id=grp["ids"][i],seed=seed,agent=route,topic=new["topic"],query=new["query"],
                     status=new["status"],uid=new["uid"],source=new["source"],published=new["published"],
                     cut=new["cut"],read=new["read"],text=new["text"],answered=new["agrees"],exact=new["quoted"],
                     verified=new["accepted"],future=new["possible_future_observation"],
                     prior=p[0,b,i].tolist(),post=p[a,b,i].tolist(),base=act[0,b,i],prediction=act[a,b,i],
                     gain=float(one_reward(p[0,path,i],p[a,path,i],truth[i])[0]),
                     correction=int(act[a,b,i]==truth[i])-int(act[0,b,i]==truth[i]))
                for column,ref in (("cold",old),("auto",auto_),("offline",origin)):
                    res.update({column+"_topic_change":int(not same(ref["topic"],new["topic"])),
                                column+"_q_change":int(not same(ref["query"],new["query"])),
                                column+"_doc_change":int(ref["uid"]!=new["uid"]),
                                column+"_passage_change":int(ref["checksum"]!=new["checksum"]),
                                column+"_publisher_change":int(ref["source"]!=new["source"])})
                out["searches"].append(res)
    for left,right in paired(s):
        a,b=arms.index(left),arms.index(right)
        change=np.any(p[a]!=p[b],axis=-1)
        out["changes"].append(dict(task=t,left=left,right=right,n=n,assigned=int(change.size),
            different_documents=int((docs[a]!=docs[b]).sum()),
            different_slots=int(((docs[a]==docs[b])&(grp["slot"][a]!=grp["slot"][b])).sum()),
            probability=int(change.sum()),seed_changes=int((act[a]!=act[b]).sum()),
            vote_changes=int((votes[a]!=votes[b]).sum()),
            **correct_test(votes[a]==truth,votes[b]==truth)))


def evaluate(s,groups,truth,rows,values,reps):
    result=defaultdict(list)
    result["requests"]=query_log(rows,values)
    mapping=lookup(s,result["requests"])
    for t,grp in groups.items():
        assert len(grp["ids"])==len(truth[t])==len(phases(t,s))
        contributions(result,t,s,grp,mapping,truth[t])
    summary(result,s,groups,truth,reps)
    n=sum(len(z["ids"])for z in groups.values())
    assert len(result["matched"])==len({r["id"]for r in result["matched"]})==n
    assert len(result["searches"])==len(routes(s))*n*len(SEEDS)
    assert len(result["effects"])==n*len(names(s))
    for tag,table_ in result.items():
        assert all(list(x)==list(table_[0])for x in table_),tag
    return result
