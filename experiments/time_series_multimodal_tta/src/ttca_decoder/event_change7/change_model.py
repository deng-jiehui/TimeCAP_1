"""Freeze assignment of all distinct readings before scoring. Never generate known inputs again."""
from change_routes import *
from window_model import previous_answers,DONE as PARENT
from claim_extras import FINAL
from check_claims import manifest

QUEST=DEST/"conditional/calls.json"
COMPLETE_READ=DEST/"conditional/complete.json"
DB_READ=DEST/"conditional/cache.sqlite"


@lru_cache(maxsize=1)
def cache():
    prior=previous_answers()
    supplement=read(PARENT)["answers"]
    assert not set(prior)&set(supplement)
    prior.update(supplement)
    return prior


def bind():
    return dict(assignments=sha(CHECKS),catalog=sha(INDEX_NOTE),claims=sha(FINAL),
           upstream=[sha(PARENT),sha(manifest("early"))],model=REVISION,system=digest(SYSTEM),
           code=sha(Path(__file__)),seed=SEED,temperature=0,top_p=1,tokens=LIMIT,
           training_seeds=SEEDS,roles="No calibration or forward outcomes in model calls")


def instructions_to_run():
    start=monotonic()
    enrolled=enroll()
    memo=cache()
    mapping=[]
    unseen={}
    reused=set()
    roles=Counter()
    equal=0
    for t in TASKS:
        for i in index(t,"forward"):
            chosen=enrolled["traces"][t][str(i)]
            group={}
            for mode,key,(prompt,nlabels) in programs(t,i,chosen):
                h=Model.key(prompt,nlabels)
                roles[mode]+=1
                if not key:assert h in memo
                if h in memo:reused.add(h)
                else:unseen[h]=(prompt,nlabels)
                assert (mode,key) not in group
                group[mode,key]=h
                mapping.append((t,i,mode,key,h))
            for uid in set(chosen.values())-{""}:
                pairs=extract(one(uid))
                if pairs and not moved(pairs):
                    assert len({group[k,uid] for k in ORDERS})==1
                    equal+=1
    assert equal>0
    config=dict(version=bind(),old=sorted(reused),new=list(unseen),mapping=mapping,role=dict(roles),equal=equal)
    if not QUEST.exists():
        assert not PACKAGE.exists() and not PREDICTION.exists()
        publish(QUEST,dict(spec=config,utc=utc(),seconds=monotonic()-start))
    assert digest(read(QUEST)["spec"])==digest(config)
    print(utc(),roles,"identical",equal,"reused",len(reused),"new",len(unseen),flush=True)
    return unseen


def run(physical):
    if COMPLETE_READ.exists():return response_data()
    assert not PACKAGE.exists() and not FINISHED.exists()
    start=monotonic()
    pending=instructions_to_run()
    # Physical RTX 3090 0/1 map to CUDA logical 2/3. The model verifies the same GPU before loading.
    hardware(physical)
    model=Model(DB_READ,physical)
    try:
        values=model.run("evidence with matched controls",list(pending.values()))
        for (k,(_,n)),(token,x) in zip(pending.items(),values,strict=True):
            assert token==k and n==len(x) and min(x)>0 and abs(sum(x)-1.)<1.e-8
    finally:model.close()
    with sqlite3.connect(DB_READ.as_uri()+"?mode=ro",uri=True) as c:
        stats=c.execute("select count(*),sum(tokens),sum(generated) from replies").fetchone()
    assert len(pending)==stats[0]
    publish(COMPLETE_READ,dict(identity=sha(QUEST),device=model.device,counts=stats,values=dict(values),
              utc=utc(),seconds=monotonic()-start))
    return response_data()


@lru_cache(maxsize=1)
def response_data():
    cfg=read(QUEST)["spec"]
    saved=read(COMPLETE_READ)
    assert cfg["version"]==bind() and saved["identity"]==sha(QUEST)
    assert set(saved["values"])==set(cfg["new"])
    memory={k:cache()[k] for k in cfg["old"]}
    assert not set(cfg["new"])&set(cache())
    memory.update(saved["values"])
    groups=defaultdict(dict)
    for t,i,mode,k,code in cfg["mapping"]:
        groups[t,i][mode,k]=np.array(memory[code],float)
    assert sum(map(len,groups.values()))==len(cfg["mapping"])
    return groups


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("action",choices=("prepare","infer","verify"))
    parser.add_argument("--physical",type=int,choices=(0,1))
    a=parser.parse_args()
    QUEST.parent.mkdir(parents=True,exist_ok=True)
    with (QUEST.parent/"reading.lock").open("a+") as handle:
        flock(handle,LOCK_EX|LOCK_NB)
        if a.action=="prepare":instructions_to_run()
        if a.action=="infer":print(len(run(a.physical)))
        if a.action=="verify":print(len(response_data()))
