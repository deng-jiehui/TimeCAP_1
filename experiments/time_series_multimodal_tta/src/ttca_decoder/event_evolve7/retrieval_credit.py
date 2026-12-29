"""Train choices of external news, not a second forecast model. Earlier realized outcomes only."""
from news_reader import *
from reader import apply
from proof_tests import STRENGTH,LOSS_CAP
from itertools import permutations

CREDITS=RUN/"feedback"
CHECKPOINTS=RUN/"policies"
BALLOTS=RUN/"preference_design.json"
EVIDENCE="support"
PRIZE="impact"
NOISE="placebo"
FIXED="offline"
BOTH=(EVIDENCE,PRIZE,NOISE)
DEPLOY=(*BOTH,FIXED)
HYPER=dict(rank=RANK,alpha=16,lr=LR,batch=BATCH,epochs=3,beta=2.0,decay=.01,clip=1.0,
           likelihood=.1,layer="last MLP down_proj",reference="frozen 9B per-token normalized")
STRATEGY="warm train, two blocks of history separated by a gap, preflight before review, no review feedback"


def checkpoint(s,policy,seed):
    assert policy in (BOTH if s=="first" else DEPLOY)
    return CHECKPOINTS/s/f"{policy}_r{RANK}_lr2e4_b{BATCH}_s{seed}.pt"


def weights_ready(s):return CHECKPOINTS/s/"complete.json"


def preference_file(s):return CREDITS/s/"complete.json"


def scope():
    return tuple(check()["qualified"])


def new_tag(version,seed):return version+"_"+str(seed)


def info(r,values):
    answer=r["keys"]
    k=r["uid"]
    t,s,i=r["task"],r["stage"],r["i"]
    if k:
        body=passage(t,k,r["slot"])[0]
        a=np.array(values[answer["answer"]])
        quote_=values[answer["quote"]]
        offered,found=inspect_quote(quote_,body)
        direct=bool(a.argmax()==0)
        probability=float(a[0])
    else:offered=found=direct=False;probability=0.;quote_=""
    return dict(quoted=found,offered=offered,probability=probability,agrees=direct,accepted=direct and found,
                relevance=float(probability*found),citation=digest(quote_))


def update(prior,row,values,kind="read"):
    if not row["uid"]:return prior
    keys=row["keys"]
    a=np.array(values[keys[kind]])
    b=np.array(values[keys["base"]])
    return apply(prior,np.log(a/b),STRENGTH,LOSS_CAP)


def one_reward(prior,post,label):
    target=np.eye(prior.shape[-1])[label]
    return .5*(((prior-target)**2).sum(-1)-((post-target)**2).sum(-1))


def records(s):
    assert s in EPOCHS
    allowed=scope()
    y={t:raw(t,s) for t in allowed}
    req=confirm(s)
    values=all_replies(s)
    leads={(x["id"],x["tag"]):x for group in batch(s)for x in group}
    records=[]
    seen=set()
    for r in req["rows"]:
        t,i=r["task"],r["i"]
        z=data(t,s)
        model=r["route"]
        lead=leads.get((r["id"],model))
        utility=None
        before=[]
        after=[]
        change=0
        delta=[]
        if t in allowed:
            prior=z["p"][:,i]
            post=update(prior,r,values)
            change=int(np.any(post!=prior))
            delta=one_reward(prior,post,y[t][i]).tolist()
            utility=float(np.mean(delta))
            before=prior.mean(0).tolist()
            after=post.mean(0).tolist()
        assert (model=="auto")== (lead is None)
        if lead is not None:
            assert text_of(lead)==r["query"]
            seen.add((r["id"],model))
        records.append(dict(task=t,stage=s,i=i,id=r["id"],route=model,topic=r["topic"],uid=r["uid"],
             raw=lead["raw"] if lead is not None else "",status=r["status"],passage=r["checksum"],
             cutoff=r["cut"],available=r["published"],source=r["source"],prose=r["text"],
             **info(r,values),impact=utility,by_seed=delta,changed=change,prior=before,post=after))
    assert len(seen)==len(leads)
    return records


def eligible_leads(entries):
    # Distinct spelling alone is never a reason for a feedback preference.
    return [x for x in entries if x["status"]=="search" and x["uid"] and
            decode(x["raw"])[0]=="search" and 0<len(x["raw"])<430]


def contrast(items,field,substitute_stop=False):
    candidates=eligible_leads(items)
    if len({v["uid"]for v in candidates})<2:return
    if any(x[field] is None for x in candidates):return
    if substitute_stop and max(v[field] for v in candidates)<0:
        candidates.append(dict(route="abstain",uid="",raw="STOP",impact=0.,passage=""))
    # Select the largest strictly ordered difference between *different documents* at a single origin.
    pairs=[(a,b)for a,b in permutations(candidates,2) if a["uid"]!=b["uid"] and a[field]>b[field]
           and a["passage"]!=b["passage"] and a["raw"]!=b["raw"]]
    if not pairs:return
    hi,lo=max(pairs,key=lambda ab:ab[0][field]-ab[1][field])
    ref=items[0]
    assert all(x["id"]==ref["id"] and x["task"]==ref["task"] for x in items)
    return dict(task=ref["task"],stage=ref["stage"],i=ref["i"],id=ref["id"],objective=field,
              preferred=hi["raw"],rejected=lo["raw"],positive=hi["route"],negative=lo["route"],
              first=hi["uid"],second=lo["uid"],best=hi[field],worst=lo[field],gap=hi[field]-lo[field])


def candidate_sets(s,entries):
    by_id=defaultdict(dict)
    for r in entries:
        if r["route"]!="auto":by_id[r["id"]][r["route"]]=r
    assert len(by_id)==sum(len(phases(t,s)) for t in TASKS)
    for series in by_id.values():
        common=[series[a] for a in COLD]
        yield "ordinary",common
        if s=="second":
            for seed in SEEDS:
                # Again compare exactly three requests: refreshed lead plus the same two alternative leads.
                name=new_tag(PRIZE,seed)
                yield name,[series[name],*common[1:]]


def contrasts(s,entries):
    result=defaultdict(list)
    for name,items in candidate_sets(s,entries):
        evidence=contrast(items,"relevance")
        if evidence:result[name].append(evidence)
        payoff=contrast(items,"impact",substitute_stop=True)
        if payoff:
            assert payoff["task"] in scope()
            result[name].append(payoff)
    return dict(result)


def pair_for(s,policy,seed,book=None):
    if book is None:book=read(preference_file(s))["pairs"]
    tag=new_tag(PRIZE,seed) if s=="second" and policy==PRIZE else "ordinary"
    pairs=book[tag]
    objective=[dict(x)for x in pairs if x["objective"]=="impact"]
    support=[dict(x)for x in pairs if x["objective"]=="relevance"]
    if policy==EVIDENCE:return support
    if policy==NOISE:
        rng=np.random.default_rng(seed+(s=="second"))
        for j in rng.permutation(len(objective))[:len(objective)//2]:
            p=objective[j]
            p["preferred"],p["rejected"]=p["rejected"],p["preferred"]
            p["first"],p["second"]=p["second"],p["first"]
            p["objective"]="flipped"
    return support+objective


def inputs_(s):
    return dict(design=sha(BALLOTS),stage=s,binding=sha(rawfile(s)),replies=[sha(jobfile(s,k))for k in JOBS],
                seed=SEED,qualified=list(scope()),assignment=sha(MARK))


def feedback(s):
    target=preference_file(s)
    if not target.exists():
        assert not PLAN.exists() and not weights_ready(s).exists()
        if s=="second":assert weights_ready("first").exists()
        t0=monotonic()
        values=records(s)
        pairs=contrasts(s,values)
        table_=table(target.parent/"assignments.csv",values)
        summary={k:dict(Counter(r["objective"] for r in v))for k,v in pairs.items()}
        for rows in pairs.values():
            for x in rows:
                assert x["gap"]>0 and x["first"]!=x["second"] and x["preferred"]!=x["rejected"]
        publish(target,dict(info=inputs_(s),pairs=pairs,summary=summary,report=table_,utc=utc(),
               seconds=monotonic()-t0,code=sha(Path(__file__))))
    saved=read(target)
    assert saved["info"]==inputs_(s) and saved["code"]==sha(Path(__file__))
    assert saved["report"]==sha(target.parent/"assignments.csv")
    return saved


def test():
    # Known rows test both measurement and exact abstention, without access to any development labels.
    v=dict(task="a",stage="first",i=0,id="one",route="head",uid="x",status="search",
           raw="storm path | storm track and wind forecast for today",impact=-.1,passage="xx")
    u=dict(v,impact=-.04,raw="rain report | how much rain has already fallen")
    assert not contrast([v,u],"impact",True)
    u.update(uid="y",passage="alt")
    assert contrast([v,u],"impact",True)["preferred"]=="STOP"
    u["impact"]=.04
    assert contrast([v,u],"impact",True)["preferred"]==u["raw"]
    u["impact"]=None
    assert contrast([v,u],"impact",True) is None
    for z in (2,3):
        p=np.full((3,z),1./z)
        np.testing.assert_array_equal(update(p,dict(uid=""),{}),p)
        assert np.all(one_reward(p,np.eye(z)[[0]*3],0)>0)
    print("verified same article, stop, improvement, unavailable feedback and exact prior")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("stage",choices=(*EPOCHS,"test"))
    args=cli.parse_args()
    if args.stage=="test":test()
    else:
        target=preference_file(args.stage)
        target.parent.mkdir(parents=True,exist_ok=True)
        with (target.parent/"feedback.lock").open("a+")as lock:
            flock(lock,LOCK_EX|LOCK_NB)
            print(feedback(args.stage)["summary"])
