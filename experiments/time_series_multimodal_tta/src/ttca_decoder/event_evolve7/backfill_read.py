"""New replies only. Same queries and one-document budget on the second training segment."""
from backfill_rank import *
from retrieval_credit import info, candidate_sets, contrast

REPLAY=FOLLOWUP/"readers.sqlite"
REPORT=FOLLOWUP/"diagnostic.json"
SUMMARY=FOLLOWUP/"by_question.csv"


def receipt(mode):return FOLLOWUP/("additional_"+mode+".json")


def signature_(mode):
    assert CHANNEL=="second" and mode in JOBS
    return dict(assignment=sha(ASSIGN),phase=CHANNEL,role=mode,model=REVISION,seed=SEED,limit=LIMIT,
          temperature=0.,top_p=1.,system=digest(SYSTEM),reader=sha(Path(__file__)),
          credit=sha(HERE/"retrieval_credit.py"),use_outcomes=False,forecast=False)


def inputs():
    assert ASSIGN.exists()
    entry=build()
    indexed,work=compile_diagnostic(entry["rows"])
    assert indexed==entry["rows"]
    previous=all_replies(CHANNEL)
    assert set(work["score"]).isdisjoint(work["quote"])
    for k,jobs in work.items():
        assert len(jobs)==entry["counts"][k] and set(previous).isdisjoint(jobs)
        assert all((n==3 if k=="score" else n==0)for _,n in jobs.values())
    return entry,work,previous


def check_values(values,work):
    assert values.keys()==work.keys()
    for h,(_,n) in work.items():
        v=values[h]
        if n:assert len(v)==n and abs(sum(v)-1)<1.e-7 and min(v)>0
        else:assert isinstance(v,str)


def saved(mode,jobs):
    mark=read(receipt(mode))
    assert mark["spec"]==signature_(mode)
    check_values(mark["values"],jobs)
    return mark["values"]


def run_new(device):
    entry,work,_=inputs()
    llm=None
    try:
        for m,tasks in work.items():
            if not receipt(m).exists():
                started=monotonic()
                if tasks and llm is None:
                    # The launcher maps ustc physical 0/1 to CUDA 2/3. Model checks visible RTX 3090.
                    hardware(device)
                    llm=Model(REPLAY,device)
                items=llm.run("second body "+m,list(tasks.values()))if tasks else []
                values=dict(items)
                check_values(values,tasks)
                publish(receipt(m),dict(spec=signature_(m),values=values,device=llm.device if tasks else None,
                     seconds=monotonic()-started,utc=utc()))
            assert len(saved(m,tasks))==entry["counts"][m]
    finally:
        if llm is not None:llm.close()
    return entry["counts"]


def pair_map(rows):
    out=defaultdict(dict)
    for label,candidates in candidate_sets(CHANNEL,rows):
        item=contrast(candidates,"relevance")
        if item:
            assert item["id"] not in out[label]
            out[label][item["id"]]=item
    return dict(out)


def with_support(row,leads,values):
    raw=leads.get((row["id"],row["route"]))
    assert (raw is None)==(row["route"]=="auto")
    return dict(row,raw=raw or "",passage=row["checksum"],**info(row,values))


def aggregate(pairs):
    counts=Counter(n=len(pairs))
    for old,new in pairs:
        a,b=old["accepted"],new["accepted"]
        counts.update(dict(exposed=bool(new["choices"]),switched=new["uid"]!=old["uid"],
            stops=old["status"]=="stop",invalid=old["status"] not in ("search","stop"),
            no_match=old["status"]=="search" and not old["uid"],prior=a,now=b,gained=b and not a,
            lost=a and not b,new_supported=new["hit_extra"]and b,prose_before=old["text"],prose_now=new["text"]))
    assert counts["now"]-counts["prior"]==counts["gained"]-counts["lost"]
    return dict(counts)


def compare_pairs(before,after):
    shared=before.keys()&after.keys()
    return dict(initial=len(before),final=len(after),added=len(after.keys()-before.keys()),
        removed=len(before.keys()-after.keys()),shared=len(shared),
        new_winner=sum(before[k]["preferred"]!=after[k]["preferred"] for k in shared),
        different_article=sum(before[k]["first"]!=after[k]["first"] for k in shared))


def diagnostic(verify=False):
    spec=dict(records={m:sha(receipt(m))for m in JOBS},reader=sha(Path(__file__)),requests=sha(ASSIGN))
    if verify:assert REPORT.exists()
    if not REPORT.exists():
        t0=monotonic()
        entry,work,bank=inputs()
        for m,tasks in work.items():bank.update(saved(m,tasks))
        leads={(a["id"],a["tag"]):a["raw"] for group in batch(CHANNEL)for a in group}
        prior=[with_support(a,leads,bank)for a in confirm(CHANNEL)["rows"]]
        with expanded():current=[with_support(a,leads,bank)for a in entry["rows"]]
        by_route,by_task=defaultdict(list),defaultdict(list)
        for a,b in zip(prior,current,strict=True):
            assert all(a[k]==b[k] for k in ("id","route","raw","query","status","cut","end"))
            if a["uid"]==b["uid"]:
                assert all(a[k]==b[k] for k in ("slot","checksum","accepted","relevance","citation"))
            else:
                assert b["choices"]>0 and b["published"]<=a["cut"]
            by_route[a["route"]].append((a,b))
            by_task[a["task"]].append((a,b))
        assert len(by_route)==len(by_task)==7 and all(len(v)==107 for v in by_route.values())
        summary=[dict(route=k,**aggregate(v))for k,v in by_route.items()]
        assert sum(x["switched"]for x in summary)==entry["changed"]
        old,new=pair_map(prior),pair_map(current)
        assert old.keys()==new.keys()
        labels={k:compare_pairs(old[k],new[k])for k in old}
        manifest=table(SUMMARY,summary)
        publish(REPORT,dict(spec=spec,report=manifest,questions=summary,training_pairs=labels,
            tasks={k:aggregate(v)for k,v in by_task.items()},training_only=True,outcomes=False,
            rule="Direct answer + verbatim quote. Inspect each route at every training origin including stop.",
            additional={k:list(v.values())for k,v in new.items()},utc=utc(),seconds=monotonic()-t0))
    z=read(REPORT)
    assert z["spec"]==spec and z["report"]==sha(SUMMARY)
    return z["training_pairs"]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("plan","run","audit","verify"))
    p.add_argument("--physical",type=int,choices=(0,1))
    opt=p.parse_args()
    with (FOLLOWUP/"reader.lock").open("a+")as handle:
        flock(handle,LOCK_EX|LOCK_NB)
        if opt.mode=="plan":print(inputs()[0]["counts"])
        elif opt.mode=="run":print(run_new(opt.physical))
        else:print(diagnostic(opt.mode=="verify"))
