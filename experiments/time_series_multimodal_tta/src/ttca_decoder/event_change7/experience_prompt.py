"""The generated recommendation can be executed only if the actual earlier feedback is visible too."""
from lesson_review import *
import lesson_review

ACCESS=PROMPTS/"feedback_access.json"
AGENTS=(*VERSIONS,"ledger")


def history(t,i):
    subject,generic=feedback()
    sources={}
    for k in choices(t,i):
        d=finding(k)
        name=d["source"]
        family=kind(d)
        records=subject[t].get(name,[])
        if records:tag="Same provider "+name
        else:
            records=generic.get(family,[])
            tag="Broader class across earlier cases: "+family.replace("future release","issued forecast")
        if records:
            sources[tag]=(len(records),sum(v>0 for v in records),float(np.mean(records)))
    return "\n".join(f"- {key}. Count {n}, helped {helped}, mean reduction {value:+.5f}."
                     for key,(n,helped,value) in sorted(sources.items()))


def visible(t):
    a=instructions()
    return [(i,message(t,i,a+"\nResolved cases before the whole current period. Positive Brier loss reduction "
          "means better; negatives mean worse. Broad averages are not direct evidence for a new provider. "
          "Small samples are uncertain. Missing entries are unknown.\n"+history(t,i))) for i in index(t,"forward")]


def config():
    return dict(source=sha(VALIDATED),version=sha(Path(__file__)),catalog=sha(INDEX_NOTE),
                earlier=sha(CREDIT),reader=input_(),seed=SEED)


@lru_cache(maxsize=None)
def questions(t,version):
    if version!="ledger":return all_queries(t,version)
    v=read(PROMPTS/"ledger"/(t+".json"))
    assert v["config"]==config()
    out={}
    for row,(i,text) in zip(v["requests"],visible(t),strict=True):
        assert row["id"]==clock(t)["ids"][i] and row["key"]==Model.key(text,0)
        assert (row["status"],row["q"])==parse(row["text"],allow_stop=True)
        out[i]=row
    return out


def check_access():
    audit=read(ACCESS)
    assert audit["settings"]==config()
    stats=Counter()
    for t in TASKS:
        assert audit["tasks"][t]==sha(PROMPTS/"ledger"/(t+".json"))
        stats.update(row["status"] for row in questions(t,"ledger").values())
    assert sum(stats.values())==screen()["totals"]["forward"]
    return stats


def run(physical):
    if ACCESS.exists():return check_access()
    reviewed()
    assert not PACKAGE.exists() and not PREDICTION.exists()
    db=PROMPTS/"ledger.sqlite"
    start=monotonic()
    # Only physical 0/1 on ustc, mapping to logical CUDA 2/3. hardware() and Model() check visibility.
    hardware(physical)
    model=Model(db,physical)
    hashes={}
    try:
        for t in TASKS:
            file=PROMPTS/"ledger"/(t+".json")
            if not file.exists():
                before=monotonic()
                requests=visible(t)
                answers=model.run(t+" ledger",[(s,0) for i,s in requests])
                entries=[]
                for (i,msg),(k,raw) in zip(requests,answers,strict=True):
                    assert k==Model.key(msg,0)
                    status,q=parse(raw,allow_stop=True)
                    entries.append(dict(id=str(clock(t)["ids"][i]),i=i,key=k,text=raw,status=status,q=q))
                publish(file,dict(config=config(),requests=entries,elapsed=monotonic()-before,utc=utc()))
            questions(t,"ledger")
            hashes[t]=sha(file)
    finally:model.close()
    with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as conn:
        usage=conn.execute("select count(*),sum(tokens),sum(generated),sum(generated>=48) from replies").fetchone()
    publish(ACCESS,dict(settings=config(),tasks=hashes,device=model.device,utc=utc(),usage=usage,
          seconds=monotonic()-start))
    return check_access()


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--physical",type=int,choices=(0,1),required=True)
    opt=cli.parse_args()
    with (PROMPTS/"ledger.lock").open("a+") as f:
        flock(f,LOCK_EX|LOCK_NB)
        print(run(opt.physical))
