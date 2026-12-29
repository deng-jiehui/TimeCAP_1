"""Reuse every frozen prediction by the full reader input. No target or assessment inputs."""
from window_routes import *
from ask_facts import Model,REVISION,hardware,LIMIT,SYSTEM
from check_claims import CACHE_DB
from claim_extras import FINAL
import sqlite3

PRIOR=(CACHE_DB,FINAL.parent/"questions.sqlite")
TASK_LIST=RESULTS/"inference/jobs.json"
DONE=TASK_LIST.parent/"complete.json"
NEW_DB=TASK_LIST.parent/"new.sqlite"


def previous_answers():
    records={}
    for f in PRIOR:
        with sqlite3.connect(f.as_uri()+"?mode=ro",uri=True) as con:
            for k,res in con.execute("SELECT key,result FROM replies"):
                assert k not in records
                records[k]=json.loads(res)
    return records


def binding():
    return dict(code={n:sha(WINDOW_CODE/(n+".py")) for n in ("window_model","window_routes","window_vectors")},
        query=sha(MARK),catalog=sha(CATALOG),gap=sha(UPDATE),vectors=[sha(STAMP),sha(ADDED)],
        parent=[sha(f) for f in PRIOR],forecast=sha(FORECAST),strong=sha(PLAN_SPECS),
        seed=SEED,temperature=0,top_p=1,max_new_tokens=LIMIT,model=REVISION,system=digest(SYSTEM),
        no_outcomes=True,screen=validate_screen()["metrics"])


def work():
    start=monotonic()
    verify_extra()
    stats=matches()
    saved=previous_answers()
    keys=[]
    calls={}
    for p in STAGES:
        for t in TASKS:
            for i in points(t,p):
                for role,k,(text,n) in requests(t,p,i):
                    code=Model.key(text,n)
                    if not k:assert code in saved
                    if code not in saved:calls[code]=(text,n)
                    keys.append([p,t,i,role,k,code])
    prior=set(row[-1] for row in keys)&set(saved)
    config=dict(identity=binding(),coverage=stats,rows=keys,prior=sorted(prior),new=list(calls))
    if not TASK_LIST.exists():
        assert not LOCKED.exists() and not COMPLETE.exists()
        publish(TASK_LIST,dict(program=config,utc=utc(),seconds=monotonic()-start))
    assert read(TASK_LIST)["program"]==config
    print(utc(),"unique",len(prior)+len(calls),"shared",len(prior),"additional",len(calls),stats,flush=True)
    return calls


def run(physical):
    start=monotonic()
    assert not COMPLETE.exists() and not FROZEN.exists()
    if DONE.exists():return answers()
    jobs=work()
    hardware(physical)
    # On ustc physical 0 -> CUDA_VISIBLE_DEVICES=2, 1 -> 3. Model rechecks name and UUID before loading.
    model=Model(NEW_DB,physical)
    try:output=model.run("new readings",list(jobs.values()))
    finally:model.close()
    with sqlite3.connect(NEW_DB.as_uri()+"?mode=ro",uri=True) as con:
        count=con.execute("SELECT count(*),sum(tokens),sum(generated) FROM replies").fetchone()
    assert len(output)==count[0]==len(jobs)
    for k,(token,values) in zip(jobs,output,strict=True):
        assert k==token and len(values)==jobs[k][1] and min(values)>0 and abs(sum(values)-1)<1.e-6
    publish(DONE,dict(config=sha(TASK_LIST),device=model.device,utc=utc(),seconds=monotonic()-start,
            answers=dict(output),count=count))
    answers()


@lru_cache(maxsize=1)
def answers():
    v=read(DONE)
    cfg=read(TASK_LIST)["program"]
    assert cfg["identity"]==binding() and v["config"]==sha(TASK_LIST)
    full=previous_answers()
    assert set(cfg["prior"])<=set(full) and set(v["answers"])==set(cfg["new"]) and not set(v["answers"])&set(full)
    full.update(v["answers"])
    values=defaultdict(dict)
    for p,t,i,role,k,code in cfg["rows"]:
        values[t,p][i,role,k]=np.array(full[code],float)
    assert sum(map(len,values.values()))==len(cfg["rows"])
    return values


if __name__=="__main__":
    arg=ArgumentParser()
    arg.add_argument("action",choices=("allocate","infer","verify"))
    arg.add_argument("--physical",choices=(0,1),type=int)
    opts=arg.parse_args()
    TASK_LIST.parent.mkdir(parents=True,exist_ok=True)
    with (TASK_LIST.parent/"writer.lock").open("a+") as handle:
        flock(handle,LOCK_EX|LOCK_NB)
        if opts.action=="allocate":work()
        if opts.action=="infer":run(opts.physical)
        if opts.action=="verify":print(len(answers()))
