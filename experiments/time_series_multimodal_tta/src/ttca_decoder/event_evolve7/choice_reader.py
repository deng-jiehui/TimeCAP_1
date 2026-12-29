"""Budgeted opening. The downstream reader never sees the search order or the opening letter."""
from open_reports import *

DYNAMIC="trained"
MODES_=(A,B,DYNAMIC)


def stage_(mode):
    assert mode in MODES_
    return A if mode==A else B


def path_(mode):return SEARCH/(mode+"_reads.json")


def cache_path(mode,job):return SEARCH/(mode+"_read_"+job+".json")


def bindings(mode):
    s=stage_(mode)
    if mode==DYNAMIC:return [page_file(s,identifier(TRAINED_CHOICE,b))for b in SEEDS]
    return [page_file(s,COLD_CHOICE)]


def decision_rows(mode):
    s=stage_(mode)
    assert all(x.exists()for x in bindings(mode))
    for seed in (SEEDS if mode==DYNAMIC else (None,)):
        for r in open_results(s,seed):
            yield seed,r


@lru_cache(maxsize=2)
def top_rows(s):
    return {(a["id"],a["route"]):a for src in plans(s)for a in matched(src,EDIT)}


def replace_row(default,r,seed):
    assert (r["first"],r["first_slot"])==(default["uid"],default["slot"])
    assert r["query"]==default["query"] and r["end"]==default["end"]
    proposed=r["chosen"]
    out=dict(default,choice=r["decision"],chooser_seed=seed,original=default["uid"],letter=r["letter"],
             status_before=default["status"],keys={},rank=proposed["rank"] if proposed else -1)
    if not proposed:
        assert not default["uid"] and r["decision"]==NA
        return out
    k,j=proposed["uid"],proposed["slot"]
    t,s,i=r["task"],r["stage"],r["i"]
    if not k:
        assert r["decision"]==SKIP and default["uid"]
        return dict(out,status="stop",uid="",slot=-1,start=-1,finish=-1,checksum="",source="",kind="",
                    published=None,text=False,new_doc=False,changed_doc=False)
    assert k in (available_(t,s,i)if r["amended"]else all_keys(t,s,i))
    doc=detail(k)
    assert valid(doc,PLACES[t],r["cut"],r["end"])
    text,l,u,slot=passage(t,k,j)
    assert text and slot==j
    delta=k!=default["uid"]
    return dict(out,uid=k,slot=slot,start=l,finish=u,checksum=digest(text),source=doc["source"],
          kind=doc["kind"],published=doc["ts"],text=readable(doc),new_doc=k==r["context"],changed_doc=delta)


def base_spec(mode):
    phase=stage_(mode)
    return dict(code=sha(Path(__file__)),design=sha(LAW),pages=sha(QUERIES),stage=phase,group=mode,
        outputs=[sha(x)for x in bindings(mode)],input={s:sha(requests(s))for s in plans(phase)},
        earlier={s:[sha(answers(s,m))for m in JOBS]for s in plans(phase)},
        preview=[sha(cache_path(B,m))for m in JOBS] if mode==DYNAMIC else [],seed=SEED,limit=LIMIT,
        system=digest(SYSTEM),model=REVISION,temperature=0,top_p=1)


@lru_cache(maxsize=3)
def baseline(mode):
    # The edition replay stores exactly the same prompts and uses its own previous stage as a cache.
    source=A if mode==A else ADD
    assert all(answers(source,m).exists()for m in JOBS)
    z=judge(source).copy()
    if mode==DYNAMIC:
        for job in JOBS:
            saved=read(cache_path(B,job))
            assert saved["spec"]==spec_(B,job)
            assert not set(z).intersection(saved["values"])
            z.update(saved["values"])
    return z


def workload(mode,rows):
    z=baseline(mode)
    jobs={m:{}for m in JOBS}
    allowed=registered()["use_labels"]
    records=[]
    with expanded():
        for x in rows:
            ks={}
            for kind,(txt,n)in unit_jobs(x):
                if kind not in ("answer","quote")and x["task"]not in allowed:continue
                h=Model.key(txt,n)
                ks[kind]=h
                if h not in z:jobs["score" if n else "quote"][h]=txt,n
            if x["choice"]in (EXPERIENCE,NA):
                first=top_rows(stage_(mode))[x["id"],x["route"]]
                assert x["uid"]==first["uid"] and first["keys"]==ks
            records.append(dict(x,keys=ks))
    return records,jobs


@lru_cache(maxsize=3)
def prepare_(mode):
    spec=base_spec(mode)
    dest=path_(mode)
    if not dest.exists():
        start=monotonic()
        pairs=list(decision_rows(mode))
        orig=top_rows(stage_(mode))
        with expanded():rows=[replace_row(orig[v["id"],v["route"]],v,b)for b,v in pairs]
        assert len(set((x["id"],x["route"],x["chooser_seed"])for x in rows))==len(rows)
        records,jobs=workload(mode,rows)
        total=dict(Counter(x["choice"]for x in records))
        publish(dest,dict(spec=spec,rows=records,counts={m:len(c)for m,c in jobs.items()},decisions=total,
                n=len(rows),utc=utc(),seconds=monotonic()-start))
    z=read(dest)
    assert z["spec"]==spec
    return z


def spec_(mode,job):return dict(source=sha(path_(mode)),scope=base_spec(mode),operation=job)


def validate_values(values,work):
    assert set(values)==set(work)
    for k,(_,n)in work.items():
        v=values[k]
        if n:assert len(v)==n and min(v)>0 and abs(sum(v)-1.)<1.e-7
        else:assert isinstance(v,str)


def read_jobs(mode,selection,device=None):
    req=prepare_(mode)
    rows,work=workload(mode,req["rows"])
    assert rows==req["rows"] and all(len(v)==req["counts"][m]for m,v in work.items())
    results=baseline(mode).copy()
    model=None
    try:
        for m in selection:
            path=cache_path(mode,m)
            jobs=work[m]
            if not path.exists():
                t0=monotonic()
                if jobs and model is None:
                    # ustc physical 0/1 map to CUDA 2/3. Verify RTX 3090 before using the shared model.
                    hardware(device)
                    model=Model(SEARCH/(mode+"_"+selection[0]+".sqlite"),device)
                out=model.run(mode+" opening "+m,list(jobs.values()))if jobs else []
                assert list(jobs)==[k for k,_ in out]
                validate_values(dict(out),jobs)
                publish(path,dict(spec=spec_(mode,m),values=dict(out),seconds=monotonic()-t0,
                       device=model.device if jobs else None,utc=utc()))
            v=read(path)
            assert v["spec"]==spec_(mode,m)
            validate_values(v["values"],jobs)
            results.update(v["values"])
    finally:
        if model:model.close()
    return results


@lru_cache(maxsize=3)
def complete(mode):
    assert all(cache_path(mode,job).exists()for job in JOBS)
    return read_jobs(mode,JOBS)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=MODES_)
    p.add_argument("job",choices=(*JOBS,"both","check","prepare"))
    p.add_argument("--physical",type=int,choices=(0,1))
    args=p.parse_args()
    from contextlib import ExitStack
    with ExitStack()as locks:
        for key_ in (JOBS if args.job in ("both","prepare","check")else (args.job,)):
            locks.enter_context(lock_("reader_"+args.mode+"_"+key_))
        if args.job=="prepare":
            v=prepare_(args.mode)
            print(v["counts"],v["decisions"])
        elif args.job=="check":print(len(complete(args.mode)))
        else:
            assert path_(args.mode).exists()
            jobs=JOBS if args.job=="both"else (args.job,)
            print(len(read_jobs(args.mode,jobs,args.physical)))
