"""Compare the two second-query methods. Read shared logits from the primary pass, never regenerate them."""
from lookup import *
from clock_vectors import MARK,SUMMARY_QUERY,ready
from check_claims import (verify_screen,Model,hardware,SYSTEM,REVISION,LIMIT,flock,LOCK_NB,LOCK_EX,SKILL,
                          judgments,verify_output,provenance)
from hashlib import sha256
import sqlite3

RESULT=FACTS/"checks"
JOBS=RESULT/"jobs.json"
FINAL=RESULT/"complete.json"


def signature():
    return dict(early=provenance("early"),queries=sha(SUMMARY_QUERY),clock=sha(MARK),seed=SEED,inventory=sha(MANUAL),
        code=code_hash("lookup","clock_query","claim_extras","clock_vectors"),max_new_tokens=LIMIT,
        temperature=0,top_p=1,screen=sha(SKILL))


def key(t,phase):return t+"_"+phase


def programs():
    # Construct all identifiers before dispatch. Identical prompts from the two passes refer to ONE key.
    existing={}
    extra={}
    ordered=defaultdict(dict)
    mapping=defaultdict(list)
    for phase in STAGES:
        for t in TASKS:
            for i,m,k,(s,n) in tasks_for(t,phase,"early"):
                existing[Model.key(s,n)]=(t,phase,i,m,k)
    for phase in STAGES:
        for t in TASKS:
            name=key(t,phase)
            for i,m,k,(s,n) in extra_jobs(t,phase):
                token=Model.key(s,n)
                if token in existing:
                    assert existing[token][:3]==(t,phase,i)
                elif token not in extra:
                    extra[token]=name
                    ordered[name][token]=(s,n)
                mapping[name].append([i,m,k,token])
    assert not set(extra)&existing.keys()
    used={row[3] for records in mapping.values() for row in records}
    return dict(ordered),dict(mapping),{k:v for k,v in existing.items() if k in used}


def allocate():
    verify_screen()
    ready()
    rows,jobs,cached=programs()
    counts={k:len(v) for k,v in rows.items()}
    plan=dict(signature=signature(),fresh=counts,cached={k:list(v) for k,v in cached.items()},
            identifiers={k:list(v) for k,v in rows.items()},jobs=jobs)
    if JOBS.exists():assert read(JOBS)==plan
    else:publish(JOBS,plan)
    print(utc(),"work",counts,"new",sum(counts.values()),"cached",len(cached),flush=True)
    return rows


def run(physical):
    assert not MANIFEST.exists()
    start=monotonic()
    rows=allocate()
    results={}
    model=None
    db=RESULT/"questions.sqlite"
    try:
        for name,req in rows.items():
            f=RESULT/(name+".json")
            if not f.exists():
                if model is None:
                    hardware(physical)
                    model=Model(db,physical)
                before=monotonic()
                data=model.run(name+" check",list(req.values()))
                result={}
                for token,(key,value) in zip(req,data,strict=True):
                    assert token==key and len(value)==req[token][1]
                    assert np.isfinite(value).all() and min(value)>0 and abs(sum(value)-1)<1.e-6
                    result[token]=value
                publish(f,dict(jobs=sha(JOBS),values=result,utc=utc(),seconds=monotonic()-before,device=model.device))
            out=read(f)
            assert out["jobs"]==sha(JOBS) and set(out["values"])==set(req)
            results[f.name]=sha(f)
    finally:
        if model is not None:model.close()
    if not FINAL.exists():
        with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as conn:
            count=conn.execute("select count(*),sum(tokens),sum(generated) from replies").fetchone()
        publish(FINAL,dict(source=sha(JOBS),utc=utc(),files=results,seconds=monotonic()-start,size=count))
    assert read(FINAL)["files"]==results


@lru_cache(maxsize=1)
def collect():
    verify_output("early")
    extra=read(FINAL)
    assert sha(JOBS)==extra["source"]
    job=read(JOBS)
    assert job["signature"]==signature()
    memo={}
    for k,s in extra["files"].items():
        f=RESULT/k
        assert sha(f)==s
        for token,v in read(f)["values"].items():
            assert token not in memo
            memo[token]=np.array(v)
    assert len(memo)==sum(job["fresh"].values())
    for token,(t,p,i,m,k) in job["cached"].items():memo[token]=judgments(t,p,"early")[i,m,k]
    return job,memo


@lru_cache(maxsize=20)
def all_data(t,p):
    job,memo=collect()
    data=dict(judgments(t,p,"early"))
    for i,m,k,token in job["jobs"][key(t,p)]:
        assert (i,m,k) not in data
        data[i,m,k]=memo[token]
    return data


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("job",choices=("allocate","run","verify"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    a=cli.parse_args()
    RESULT.mkdir(exist_ok=True,parents=True)
    with (RESULT/"active.lock").open("a+") as f:
        flock(f,LOCK_EX|LOCK_NB)
        if a.job=="allocate":allocate()
        elif a.job=="run":
            assert a.physical in (0,1)
            run(a.physical)
        else:print("verified",len(collect()[1]))
