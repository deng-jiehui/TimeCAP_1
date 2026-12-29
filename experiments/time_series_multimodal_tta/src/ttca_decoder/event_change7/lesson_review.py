"""Post-training check of a category preference. No later scores enter the numerical ledger."""
from change_request import *
import change_request as first

VALIDATED=PROMPTS/"revision.json"
FINISH=PROMPTS/"critic.json"
VERSIONS=(*VIEWS,"revised")


def ledger():
    data=feedback()[1]
    table=[]
    for k,values in data.items():
        a=np.array(values)
        improved=float(np.maximum(a,0).sum())
        worsened=float(np.minimum(a,0).sum())
        table.append(dict(family=k.replace("future release","already issued prediction"),n=len(values),
            gain=improved,harm=-worsened,net=float(a.mean()),justifies_preference=bool(improved>-worsened)))
    return sorted(table,key=lambda r:-r["net"])


def critique():
    earlier=read(BRIEF)["instruction"]
    rows=ledger()
    text="\n".join(r["family"]+f' (n={r["n"]}): total improvement {r["gain"]:.5f}, total damage {r["harm"]:.5f}, '
                 f'average improvement after damage {r["net"]:+.5f}.' for r in rows)
    condition=("No category showed positive mean improvement. Withdraw any general category preference."
               if not any(r["justifies_preference"] for r in rows) else "Keep a preference only if supported by net gain.")
    return ("Audit your earlier retrieval guideline for a probabilistic forecasting agent. The same cases can "
        "involve several sources, and frequency of helping does not measure damage.\nEarlier suggestion: "+earlier+
        "\nRecomputed from the original resolved cases:\n"+text+"\n"+condition+
        " Replace it with a single domain-independent suggestion about what kind of missing comparison "
        "to investigate and when to abstain. No ranking of sources, names, numbers, explanation or outcomes. "
        "Only the instruction, at most 24 words.")


def input_():
    return dict(old=sha(BRIEF),cases=sha(CREDIT),screen=sha(PREFLIGHT),code=sha(Path(__file__)),
         requests=sha(DIR/"change_request.py"),text=Model.key(critique(),0),model=REVISION,seed=SEED,
         temperature=0,top_p=1,max_new_tokens=LIMIT)


def instructions():
    saved=read(VALIDATED)
    assert saved["settings"]==input_() and saved["ledger"]==ledger()
    return saved["instruction"]


def review_jobs(t):
    guidance=instructions()
    assert guidance and guidance!=read(BRIEF)["instruction"]
    return [(i,message(t,i,guidance)) for i in index(t,"forward")]


@lru_cache(maxsize=None)
def all_queries(t,v):
    if v in VIEWS:return queries_for(t,v)
    assert v=="revised"
    file=PROMPTS/v/(t+".json")
    saved=read(file)
    assert saved["review"]==sha(VALIDATED)
    b={}
    for row,(i,msg) in zip(saved["requests"],review_jobs(t),strict=True):
        assert row["key"]==Model.key(msg,0) and row["id"]==clock(t)["ids"][i]
        assert (row["status"],row["q"])==parse(row["text"],allow_stop=True)
        b[i]=row
    return b


def reviewed():
    v=read(FINISH)
    assert v["revision"]==sha(VALIDATED) and v["settings"]==input_()
    counter=Counter()
    for t,h in v["files"].items():
        assert h==sha(PROMPTS/"revised"/(t+".json"))
        counter.update(r["status"] for r in all_queries(t,"revised").values())
    assert sum(counter.values())==screen()["totals"]["forward"]
    return counter


def revision(physical):
    if FINISH.exists():return reviewed()
    assert not PACKAGE.exists() and not PREDICTION.exists()
    screen()
    start=monotonic()
    assert read(BRIEF)["settings"]==signature()
    db=PROMPTS/"review.sqlite"
    files={}
    # Physical 0 and 1 (RTX 3090) map to logical CUDA 2 and 3. Model() checks the actual device.
    hardware(physical)
    model=Model(db,physical)
    try:
        if not VALIDATED.exists():
            k,text=model.run("verify earlier lesson",[(critique(),0)])[0]
            assert k==Model.key(critique(),0)
            guide=clean(text)
            assert guide and "://" not in guide
            publish(VALIDATED,dict(settings=input_(),instruction=guide,ledger=ledger(),utc=utc(),prompt=critique()))
        print(utc(),"revised",instructions(),flush=True)
        for t in TASKS:
            f=PROMPTS/"revised"/(t+".json")
            if not f.exists():
                before=monotonic()
                batch=review_jobs(t)
                new=model.run(t+" revised",[(text,0) for _,text in batch])
                rows=[]
                for (i,msg),(k,raw) in zip(batch,new,strict=True):
                    assert k==Model.key(msg,0)
                    status,q=parse(raw,allow_stop=True)
                    rows.append(dict(i=i,id=str(clock(t)["ids"][i]),key=k,text=raw,status=status,q=q))
                publish(f,dict(requests=rows,review=sha(VALIDATED),utc=utc(),elapsed=monotonic()-before))
            all_queries(t,"revised")
            files[t]=sha(f)
    finally:model.close()
    with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as conn:
        counts=conn.execute("select count(*),sum(tokens),sum(generated),sum(generated>=48) from replies").fetchone()
    publish(FINISH,dict(settings=input_(),device=model.device,work=counts,files=files,revision=sha(VALIDATED),
             seconds=monotonic()-start,utc=utc()))
    return reviewed()


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--physical",type=int,choices=(0,1),required=True)
    args=p.parse_args()
    with (PROMPTS/"revision.lock").open("a+") as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        print(revision(args.physical))
