"""Matched reading and citation generation. Never put search terms into the prediction prompt."""
from news_rank import *

TRACE=RUN/"reading"
JOBS=("score","quote")
TARGETS=("practice","later")


def rowmeta(t,s,i,name,q,topic,status,policy="",history=None):
    key,slot=hit(t,s,i,q,policy,history)
    title=full(key) if key else {}
    if key:
        chunk,a,b,j=passage(t,key,slot)
        assert j==slot and chunk
        checksum=digest(chunk)
    else:
        a=b=-1
        checksum=""
    z=data(t,s)
    return dict(task=t,stage=s,i=i,id=str(z["ids"][i]),route=name,query=q,topic=topic,status=status,
                uid=key,slot=slot,start=a,finish=b,checksum=checksum,source=title.get("source",""),
                kind=title.get("kind",""),published=title.get("ts"),text=bool(key and readable(title)),
                cut=int(z["times"][i]),end=int(z["end"][i]))


def study_rows(s):
    assert s in EPOCHS
    groups=batch(s)
    records=[]
    for j,(t,i) in enumerate(queries(s)):
        for version in groups:
            row=version[j]
            assert row["task"]==t and row["i"]==i
            records.append(rowmeta(t,s,i,row["tag"],text_of(row),row["topic"],row["status"]))
        records.append(rowmeta(t,s,i,"auto",auto(t,data(t,s),i),"","search"))
    return records


def unit_jobs(r):
    t,s,i=r["task"],r["stage"],r["i"]
    k,j,q=r["uid"],r["slot"],r["query"]
    if data(t,s)["p"].size:
        yield "base",predict(t,s,i,"",-1)
        if k:
            yield "read",predict(t,s,i,k,j)
            if s not in EPOCHS:yield "title",predict(t,s,i,k,j,"title")
    if k:
        assert q
        yield "answer",question(t,s,i,k,j,q)
        yield "quote",quote(t,s,i,k,j,q)


def signature(s):
    common=dict(vectors=sha(manifest(s)),library=sha(LIB),annex=sha(EXTRA_NOTE),
        code={x:sha(HERE/(x+".py"))for x in ("news_reader","news_proof","news_rank","news_writer")},
        base=sha(MARK),seed=SEED,temperature=0,top_p=1,tokens=LIMIT,model=REVISION,system=digest(SYSTEM))
    if s!="first":common["generation"]=sha(SELECTED/s/"complete.json")
    if s in TARGETS:common.update(frozen=sha(PLAN),routes=sha(HERE/"retrieval_eval.py"))
    return common


def rawfile(s):return TRACE/s/"requests.json"


def jobfile(s,mode):return TRACE/s/(mode+".json")


def confirm(s):
    req=read(rawfile(s))
    assert req["spec"]==signature(s)
    assert len({(r["id"],r["route"])for r in req["rows"]})==len(req["rows"])
    for r in req["rows"]:
        if not r["uid"]:continue
        assert r["uid"] in all_keys(r["task"],s,r["i"]) and r["published"]<=r["cut"]
        assert digest(passage(r["task"],r["uid"],r["slot"])[0])==r["checksum"]
    return req


def compile_jobs(records):
    work={x:{}for x in JOBS}
    saved=[]
    for r in records:
        jobs={}
        for role,(message,count) in unit_jobs(r):
            if role in jobs:raise ValueError(role)
            k=Model.key(message,count)
            jobs[role]=k
            work["score" if count else "quote"][k]=message,count
        saved.append(dict(r,keys=jobs))
    return work,saved


def prepare(s):
    check()
    checked("archive")
    verify_appendix()
    checked(s)
    if rawfile(s).exists():return confirm(s)
    started=monotonic()
    if s in EPOCHS:records=study_rows(s)
    else:
        from retrieval_eval import final_rows
        records=final_rows(s)
    jobs,rows=compile_jobs(records)
    spec=signature(s)
    assert not SEAL.exists()
    publish(rawfile(s),dict(stage=s,spec=spec,rows=rows,counts={m:len(v)for m,v in jobs.items()},
            utc=utc(),seconds=monotonic()-started))
    return confirm(s)


def results(s,mode):
    note=read(jobfile(s,mode))
    assert note["request"]==sha(rawfile(s)) and note["stage"]==s and note["role"]==mode
    assert note["count"]==len(note["values"])==read(rawfile(s))["counts"][mode]
    return note["values"]


def run(s,mode,device):
    if jobfile(s,mode).exists():return results(s,mode)
    t0=monotonic()
    req=confirm(s)
    assert not SEAL.exists()
    if s in EPOCHS:assert not PLAN.exists()
    jobs,rows=compile_jobs(req["rows"])
    assert rows==req["rows"] and len(jobs[mode])==req["counts"][mode]
    db=TRACE/s/(mode+".sqlite")
    # Shared 9B always unadapted, physical 0/1 -> logical 2/3, RTX 3090 only.
    hardware(device)
    llm=Model(db,device)
    try:replies=llm.run(s+" "+mode,list(jobs[mode].values()))
    finally:llm.close()
    assert list(jobs[mode])==[k for k,_ in replies]
    for (k,v),(_,n) in zip(replies,jobs[mode].values(),strict=True):
        if n:assert len(v)==n and abs(sum(v)-1)<1.e-7 and min(v)>0
        else:assert isinstance(v,str)
    with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as c:
        costs=c.execute("select count(*),sum(tokens),sum(generated),sum(generated>=48) from replies").fetchone()
    assert costs[0]==len(replies)
    publish(jobfile(s,mode),dict(stage=s,role=mode,request=sha(rawfile(s)),count=len(replies),values=dict(replies),
                device=llm.device,utc=utc(),seconds=monotonic()-t0,work=costs))
    return results(s,mode)


def all_replies(s):
    a=results(s,"score")
    b=results(s,"quote")
    assert not set(a)&set(b)
    return {**a,**b}


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("stage",choices=PERIODS)
    cli.add_argument("job",choices=(*JOBS,"prepare","check"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    a=cli.parse_args()
    folder=TRACE/a.stage
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/(a.job+".lock")).open("a+") as f:
        flock(f,LOCK_EX|LOCK_NB)
        if a.job=="prepare":print(prepare(a.stage)["counts"])
        elif a.job=="check":print(len(confirm(a.stage)["rows"]),len(all_replies(a.stage)))
        else:print(len(run(a.stage,a.job,a.physical)))
