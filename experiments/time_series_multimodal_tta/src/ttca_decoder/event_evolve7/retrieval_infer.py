"""Generate unrestricted new topics before opening documents. Adapter digests are part of the cache key."""
from retrieval_train import *


def previous(s):return "first"if s=="second"else "second"


def families(s):
    if s in ("second","practice"):return (PRIZE,)
    assert s=="later"
    return DEPLOY


def source(s,k,seed):
    target=checkpoint(previous(s),k,seed)
    assert sha(target)==read(target.with_suffix(".json"))["weights"]
    return target


def signature_for(s,k,seed):
    return dict(policy=k,training=previous(s),stage=s,seed=seed,checkpoint=sha(source(s,k,seed)),
                 corpus=sha(LIB),extra=sha(EXTRA_NOTE),protocol=sha(BALLOTS),code=sha(Path(__file__)))


def coded(h,q,n):
    assert n==0
    return digest([h,Model.key(q,n)])


def ensure(s,k):
    note=read(SELECTED/s/(k+"_complete.json"))
    assert k in families(s) and note["training"]==sha(weights_ready(previous(s)))
    for seed in SEEDS:
        tag=new_tag(k,seed)
        f=SELECTED/s/(tag+".json")
        assert sha(f)==note["outputs"][tag]
        sig=signature_for(s,k,seed)
        rows=fetch_rows(f,s,tag,sig)
        with updated():
            for row in rows:
                assert row["key"]==coded(sig["checkpoint"],prompt(row["task"],s,row["i"]),0)
    return note


def infer(s,k,device):
    assert s in ("second","practice","later")
    folder=SELECTED/s
    output=folder/(k+"_complete.json")
    if output.exists():return ensure(s,k)
    assert k in families(s) and not SEAL.exists()
    if s=="second":assert not PLAN.exists()
    else:assert PLAN.exists()
    verify_training(previous(s));check();corpus();extra_docs()
    start=monotonic()
    # The loader verifies idle physical 0/1, logical 2/3, RTX 3090. There is no device fallback.
    hardware(device)
    db=folder/(k+".sqlite")
    llm=Model(db,device)
    llm.model.requires_grad_(False)
    cache={}
    results={}
    try:
        for seed in SEEDS:
            tag=new_tag(k,seed)
            f=folder/(tag+".json")
            sig=signature_for(s,k,seed)
            sha_=sig["checkpoint"]
            adapter=load_adapter(llm.model,source(s,k,seed)).eval()
            with updated(),intercept(llm.model,adapter),patch.object(llm,"key",lambda q,n:coded(sha_,q,n)):
                rows=write(llm,s,tag,f,signature=sig)
            assert not llm.model.model.norm._forward_pre_hooks
            assert not llm.model.model.layers[-1].mlp.down_proj._forward_pre_hooks
            cache[tag]=sha(f)
            results[tag]=dict(Counter(row["status"] for row in rows))
            print(utc(),s,tag,results[tag],flush=True)
            del adapter
    finally:llm.close()
    with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as c:
        costs=c.execute("select count(*),sum(tokens),sum(generated),sum(generated>=48) from replies").fetchone()
    publish(output,dict(training=sha(weights_ready(previous(s))),outputs=cache,device=llm.device,utc=utc(),
           seconds=monotonic()-start,work=costs,status=results))
    return ensure(s,k)


def assemble(s):
    verify_training(previous(s))
    saved={}
    for k in families(s):saved.update(ensure(s,k)["outputs"])
    with updated():
        for row in cold(s,"cold"):
            assert row["key"]==Model.key(prompt(row["task"],s,row["i"]),0)
    path=SELECTED/s/"complete.json"
    record=dict(outputs=saved,stage=s,baseline=sha(LEADS/s/"complete.json"),
              training=sha(weights_ready(previous(s))),query_model=REVISION,design=sha(BALLOTS))
    if not path.exists():publish(path,record)
    assert read(path)==record
    return Counter(row["status"]for rows in adapt_rows(s)for row in rows)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("stage",choices=("second","practice","later"))
    cli.add_argument("job",choices=(*DEPLOY,"assemble","base"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    a=cli.parse_args()
    folder=SELECTED/a.stage
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/(a.job+".lock")).open("a+")as handle:
        flock(handle,LOCK_EX|LOCK_NB)
        if a.job=="assemble":print(assemble(a.stage))
        elif a.job=="base":
            assert a.stage in TARGETS and PLAN.exists()
            (LEADS/a.stage).mkdir(exist_ok=True,parents=True)
            with updated():print(generate(a.stage,a.physical))
        else:print(infer(a.stage,a.job,a.physical)["status"])
