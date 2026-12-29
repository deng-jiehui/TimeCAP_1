"""A single evolving policy indexed by global UTC availability, with document-only supervision."""
from question_stability import *

CALRUN=RUN/"dated_questions"
PRE=CALRUN/"preflight.json"
CALENDAR=CALRUN/"plan.json"
CHRON=CALRUN/"data.json"
WEIGHTSET=CALRUN/"fitted.json"
MADE=CALRUN/"generated.json"
RAW="all"
AFFIRM="durable"
CHECK="random"
ALGOS=(RAW,AFFIRM,CHECK)
CAL_CACHE=WIRE_CACHE/"global_calendar"


def session_(mode):
    CALRUN.mkdir(exist_ok=True,parents=True)
    f=(CALRUN/(mode+".lock")).open("a+")
    flock(f,LOCK_EX|LOCK_NB)
    return f


def inspect_prior():
    # Dedicated base assessment only. No output of this routine is used for training.
    anchor=dict(raw=sha(MARK),prior=sha(RAW_BASE/"preflight.csv"),code=sha(Path(__file__)),training=A,
                objective="No outcome reward. Original per-task historical preflight was later than these queries.")
    if not PRE.exists():
        t0=monotonic()
        rows=[]
        for t in TASKS:
            z=data(t,A)
            base=dict(task=t,n=len(z["ids"]),start=stamp(z["times"][0]),resolved=stamp(z["end"][-1]),
                      next=stamp(data(t,B)["times"][0]),use_outcome=False)
            if z["p"].size:
                # Only the mature training prefix, never the second interval or any later target.
                y=raw(t,A)
                k=z["p"].shape[-1]
                decision=vote(z["p"].argmax(-1),k)
                f,kap,ba,acc=matrices(y,decision[None],k,np.ones((1,len(y))))[0,0]
                check=permutation(y,decision,k)
                rows.append(dict(base,f1=f,kappa=kap,balanced_accuracy=ba,accuracy=acc,**check))
            else:
                rows.append(dict(base,f1=None,kappa=None,balanced_accuracy=None,accuracy=None,permutations=0,
                       permutation_p=None,role="early prior unavailable",predicted=None))
        report=table(CALRUN/"preflight.csv",rows)
        publish(PRE,dict(spec=anchor,report=report,seconds=monotonic()-t0,utc=utc()))
    v=read(PRE)
    assert v["report"]==sha(CALRUN/"preflight.csv")and v["spec"]==anchor
    return v["report"]


def plan_terms():
    assert PRE.exists()
    inspect_prior()
    return dict(code=sha(Path(__file__)),base=sha(MARK),check=sha(PRE),eligibility="zero label-based training",
         proof=sha(ASSIGNED),inputs=sha(ef.REWARD),snapshot=sha(path_(A)),reader=sha(REG),budget=HYPER,
         seed=SEED,seeds=list(SEEDS),model=REVISION,temperature=0,top_p=1,limit=LIMIT,policies=list(ALGOS),
         method="Document evidence only. Never train on realized outcomes, selection membership from a "
           "later preflight or feedback from another task's future. At each second-block origin permit exactly "
           "those first-block relevance pairs with a realized end strictly before the current cutoff in UTC. "
           "All tasks share the same policy if admissible evidence is identical. Fit each distinct prefix "
           "from the unmodified model. Keep one copy per identical gradient sequence and seed. Training examples "
           "use the original first-period order. No recalibration, holdout selection or review.",
         contrasts="Train on all mature contrasts, only those retaining their order under two readings, and "
           "matched random contrasts. Redraw within the visible pool by task and objective. Use the same seed "
           "in each prefix. Compare untrained and automatic questions with the current archive, one document. "
           "Estimate equal-task and pooled verified-answer changes by paired 8/4/16 blocks with 20000 draws. "
           "Keep all origins. No model selection. Only retrospective training diagnostics can use existing "
           "permitted outcomes. No new outcomes to be collected for the other tasks.")


def strictly_before(available,now):
    return tuple(i for i,when in available if when<now)


def choose_subsets(indices,all_rows):
    visible=[dict(all_rows[i],position=j)for j,i in enumerate(indices)]
    assert all(x["objective"]=="relevance"for x in visible)
    draw=paired_control(visible)
    return {k:[indices[j]for j,x in enumerate(draw)if k==RAW or x[flag]]
            for k,flag in ((RAW,None),(AFFIRM,SUPPORT),(CHECK,SHUFFLE))}


def schedule():
    rows=contrast_records()
    pairs=ef.decide()["pairs"]
    pool=[]
    for j,(r,x)in enumerate(zip(rows,pairs,strict=True)):
        assert (r["id"],r["position"],r["objective"])==(x["id"],j,x["objective"])
        if r["objective"]!="relevance":continue
        t,i=x["task"],x["i"]
        z=data(t,A)
        assert x["id"]==z["ids"][i] and z["times"][i]<z["end"][i]
        pool.append((j,int(z["end"][i])))
    dates=dict(pool)
    slots={};active={};changes=[]
    for t,i in queries(B):
        z=data(t,B)
        uid=str(z["ids"][i])
        cut=int(z["times"][i])
        ids=strictly_before(pool,cut)
        assert ids
        signature=digest(list(ids))[:16]
        if signature not in active:
            groups=choose_subsets(ids,rows)
            assert len(groups[AFFIRM])==len(groups[CHECK])>0
            active[signature]=groups
        assert active[signature][RAW]==list(ids)
        assert uid not in slots
        last=max(dates[x]for x in ids)
        assert last<cut and all(dates[x]>=cut for x in dates if x not in ids)
        slots[uid]=dict(task=t,i=i,cut=cut,history=signature,last=last)
        changes.append(dict(task=t,id=uid,index=i,cutoff=stamp(cut),history=signature,
            newest=stamp(last),complete=len(ids),consistent=len(active[signature][AFFIRM]),
            random=len(active[signature][CHECK]),later_excluded=len(pool)-len(ids),
            retrospective_impact_excluded=len(pairs)-len(pool)))
    return slots,active,changes


@lru_cache(maxsize=2)
def material_(create=False):
    config=plan_terms()
    if not CALENDAR.exists():
        assert create and not CHRON.exists()
        publish(CALENDAR,dict(spec=config,utc=utc()))
    assert read(CALENDAR)["spec"]==config
    if not CHRON.exists():
        assert create
        start=monotonic()
        slots,active,items=schedule()
        table_=table(CALRUN/"availability.csv",items)
        assert len(slots)==107
        publish(CHRON,dict(contract=sha(CALENDAR),slots=slots,sets=active,proof=table_,utc=utc(),seconds=monotonic()-start))
    q=read(CHRON)
    assert q["contract"]==sha(CALENDAR) and q["proof"]==sha(CALRUN/"availability.csv")
    return q


def test_dates():
    history=[(1,10),(2,21),(3,20)]
    assert strictly_before(history,10)==()
    assert strictly_before(history,20)==(1,)
    assert strictly_before(history,21)==(1,3)
    assert strictly_before(history,22)==(1,2,3)
    cases=[dict(task=str(i%2),objective="relevance",consistent=(i%4<2))for i in range(20)]
    earlier=choose_subsets(tuple(range(10)),cases)
    for r in cases[10:]:r["consistent"]=not r["consistent"]
    assert choose_subsets(tuple(range(10)),cases)==earlier
    return len(history)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("mode",choices=("test","prior","design","verify"))
    opt=cli.parse_args()
    with session_("design"):
        if opt.mode=="test":print(test_dates())
        elif opt.mode=="prior":print(inspect_prior())
        else:
            x=material_(opt.mode=="design")
            print(len(x["slots"]),{k:{g:len(ids)for g,ids in gr.items()}for k,gr in x["sets"].items()})
