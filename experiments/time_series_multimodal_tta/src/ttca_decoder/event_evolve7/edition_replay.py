"""Freeze the archive and a paired training diagnostic. No changes to official questions or validation."""
from wire_editions import *
from contextlib import contextmanager
import news_rank,news_reader

ADD="refit"
A,B=EPOCHS
PASSES=(A,B,ADD)
OFF="original"
EDIT="edited"
EVERY="all_issues"
VIEWS=(OFF,EDIT,EVERY)
REG=WIRES/"plan.json"
DB_DIR=WIRE_CACHE/"index"
MIRROR=DB_DIR/"vectors.sqlite"
IDENTITY=DB_DIR/"base.json"
NAMES=("wire","rewrites")


def enter(tag):
    lock=(WIRES/(tag+".lock")).open("a+")
    flock(lock,LOCK_EX|LOCK_NB)
    return lock


@lru_cache(maxsize=2)
def register(create=False):
    confirmed()
    verify_training(A)
    spec=dict(code=sha(Path(__file__)),protocol=sha(BALLOTS),documents=sha(ISSUES),base=sha(MARK),
        first=sha(weights_ready(A)),table=sha(preference_file(A)),original={s:[sha(rawfile(s)),
            *[sha(jobfile(s,k))for k in JOBS]]for s in EPOCHS},programs={n:sha(HERE/(n+".py"))
            for n in ("news_reader","news_rank","retrieval_credit","retrieval_train","retrieval_infer")},
        seeds=list(SEEDS),model=REVISION,temperature=0.,top_p=1.,max_tokens=LIMIT,seed=SEED,settings=HYPER,
        eligibility=list(scope()),views=list(VIEWS),fit=A,transfer=B,
        strategy="Offer the complete local issue at most once, only if the same evening paragraph changed "
          "since its previous issue. Additional descriptive control admits all issues. Original ranker and "
          "one passage per search. Do not give the generator the retrieval result. Recompute FIRST credit "
          "from eligible publications and ORIGINAL three exploratory questions. Keep one slot per original "
          "(origin, objective), prefer new contrasts if present, else old. No new example count, or selection.",
        controls="cold, automatic, original impact, and refit impact on each of three inventories",
        readout="Seen training positions only. No endpoint claim. Report answers with verbatim support for all "
          "107 second origins, eligible tasks only for the change in training Brier loss. Compare matched "
          "periods and seeds with shared 8/4/16 circular blocks and 20000 draws. No fitting on the second block.",
        frozen="original routine evidence, prior, question prompt, ranking, budget, optimizer and reader")
    if not REG.exists():
        assert create
        publish(REG,dict(spec=spec,utc=utc()))
    assert read(REG)["spec"]==spec
    return spec


def phase(s):
    assert s in PASSES
    return B if s==ADD else s


def detail(k):
    return library()["issues"].get(k)or full(k)


def body(k):
    if k not in library()["offsets"]:return spans(k)
    b=detail(k)["body"]
    return [(a,e,b[a:e])for a,e in library()["offsets"][k]]


def calendar(t,s,i):
    u=str(data(t,s)["ids"][i])
    item=library()["calendar"][u]
    assert item["phase"]==s and item["i"]==i and item["task"]==t
    return item


def available_(t,s,i):
    meta=calendar(t,s,i)
    old=all_keys(t,s,i)
    if not meta["doc"]:return old
    k=meta["doc"]
    assert k not in old and valid(detail(k),meta["where"],meta["cut"],meta["end"])
    return sorted(old+[k],key=lambda key:detail(key)["ts"],reverse=True)


@lru_cache(maxsize=1)
def extra_rows():
    from edition_fit import generated
    return generated()


def titles(tag,_):
    if tag=="wire":
        for k,d in sorted(library()["issues"].items()):
            yield semantic(d)
            for a,b,chunk in body(k):yield chunk
    else:
        assert tag=="rewrites"
        for a in extra_rows():
            q=text_of(a)
            if q:yield formatted(q)


def clear():
    for fn in (ranking,semantic_vec,paragraph,vector_table):fn.cache_clear()


@contextmanager
def private(open_db=False):
    note=dict(index=sha(VECTORS),contract=sha(REG))
    if not IDENTITY.exists():
        assert open_db and not Path(str(VECTORS)+"-wal").exists()
        DB_DIR.mkdir(exist_ok=True,parents=True)
        if not MIRROR.exists():shutil.copyfile(VECTORS,MIRROR)
        assert sha(MIRROR)==note["index"]
        publish(IDENTITY,note)
    assert read(IDENTITY)==note
    with patch.multiple(embed,INDEX=DB_DIR,DB=MIRROR,items=titles):
        try:
            clear()
            yield
        finally:clear()


@contextmanager
def expanded():
    with patch.multiple(news_rank,all_keys=available_,full=detail,spans=body),patch.object(news_reader,"full",detail):
        try:
            clear()
            yield
        finally:clear()


def marker(kind):return DB_DIR/(kind+"_dev.json")


def ingest_more(kind,physical=None):
    register()
    values=list(dict.fromkeys(code(v)for v in titles(kind,None)))
    with private(kind=="wire" and physical is not None):
        if not marker(kind).exists():
            # ustc RTX 3090 physical 0/1 to logical 2/3. When all keys exist this step is CPU-only.
            if physical is None:assert set(values)<=vector_table().keys()
            else:assert physical in (0,1)
            embed.ingest(kind,"dev",physical)
        doc=read(marker(kind))
        assert doc["spec"]["ids"]==digest(values) and doc["spec"]["model"]==EMB.name
        v=sha256()
        for key_ in values:v.update(vector_table()[key_].tobytes())
        assert v.hexdigest()==doc["hash"]
    print(utc(),"verified vectors",kind,len(values),flush=True)


def requests(s):return WIRES/(s+"_requests.json")


def answers(s,job):return WIRES/(s+"_"+job+".json")


def cached(s):
    bank=all_replies(phase(s))
    if s==ADD:
        for m in JOBS:
            extra=read(answers(B,m))
            assert extra["spec"]==answer_spec(B,m)
            assert set(bank).isdisjoint(extra["values"])
            bank.update(extra["values"])
    return bank


def suggestions(s):
    if s==ADD:
        return [dict(task=a["task"],i=a["i"],id=a["id"],route=a["tag"],query=text_of(a),topic=a["topic"],
                status=a["status"])for a in extra_rows()]
    group=confirm(s)["rows"]
    return group if s==A else [x for x in group if x["route"] in (BASIC,"auto") or x["route"].startswith(PRIZE+"_")]


def materialize(group,s):
    rows=[]
    for x in group:
        r=rowmeta(x["task"],phase(s),x["i"],x["route"],x["query"],x["topic"],x["status"])
        assert r["id"]==x["id"] and (not r["uid"]or r["published"]<=r["cut"])
        rows.append(r)
    return rows


def to_jobs(s,entries):
    known=cached(s)
    work={m:{}for m in JOBS}
    saved=[]
    allowed=register()["eligibility"]
    with expanded():
        for r in entries:
            ks={}
            for name,(msg,n)in unit_jobs(r):
                if name not in ("answer","quote")and r["task"]not in allowed:continue
                h=Model.key(msg,n)
                ks[name]=h
                if h not in known:work["score"if n else"quote"][h]=msg,n
            saved.append(dict(r,keys=ks))
    return saved,work


@lru_cache(maxsize=3)
def assign(s):
    assert s in PASSES
    register()
    group=suggestions(s)
    indexes=NAMES if s==ADD else NAMES[:1]
    spec=dict(plan=sha(REG),job=s,query=digest(group),index=[sha(marker(k))for k in indexes])
    if not requests(s).exists():
        started=monotonic()
        for k in indexes:ingest_more(k)
        with private():
            old=materialize(group,s)
            if s!=ADD:
                assert all(all(r[k]==x[k]for k in r)for r,x in zip(old,group,strict=True))
            with expanded():additional=materialize(group,s)
        merged=[]
        for x,y in zip(old,additional,strict=True):
            meta=calendar(x["task"],x["stage"],x["i"])
            if not meta["edition"]:assert x==y
            assert x["id"]==y["id"] and x["query"]==y["query"] and x["status"]==y["status"]
            for variant,r in ((OFF,x),(EVERY,y)):
                merged.append(dict(r,view=variant,amended=meta["changed"],new_doc=bool(meta["doc"] and
                                   meta["doc"]==r["uid"]),changed_doc=x["uid"]!=y["uid"]))
        rows,jobs=to_jobs(s,merged)
        assert len({(r["id"],r["route"],r["view"]) for r in rows})==len(rows)
        publish(requests(s),dict(spec=spec,rows=rows,counts={k:len(v)for k,v in jobs.items()},utc=utc(),
                  hits=sum(r["new_doc"]for r in rows),edits=sum(r["new_doc"]and r["amended"]for r in rows),
                  seconds=monotonic()-started))
    receipt=read(requests(s))
    assert receipt["spec"]==spec
    return receipt


def answer_spec(s,mode):
    return dict(assigned=sha(requests(s)),role=mode,stage=s,system=digest(SYSTEM),policy=sha(REG))


@lru_cache(maxsize=4)
def judge(s,physical=None):
    note=assign(s)
    rows,jobs=to_jobs(s,note["rows"])
    assert rows==note["rows"] and note["counts"]=={k:len(v)for k,v in jobs.items()}
    bank=cached(s)
    llm=None
    try:
        for m,work in jobs.items():
            path=answers(s,m)
            spec=answer_spec(s,m)
            if not path.exists():
                start=monotonic()
                if work and llm is None:
                    assert physical in (0,1)
                    hardware(physical)  # Physical 0/1 -> CUDA 2/3 on ustc; verify RTX 3090 before load.
                    llm=Model(WIRES/(s+"_cache.sqlite"),physical)
                records=llm.run(s+" edition "+m,list(work.values()))if work else []
                assert list(work)==[k for k,_ in records]
                publish(path,dict(spec=spec,values=dict(records),seconds=monotonic()-start,utc=utc(),
                           device=llm.device if work else None))
            note_=read(path)
            assert note_["spec"]==spec and set(note_["values"])==set(work)
            for k,(_,n)in work.items():
                v=note_["values"][k]
                if n:assert len(v)==n and min(v)>0 and abs(sum(v)-1)<1.e-7
                else:assert isinstance(v,str)
                bank[k]=v
    finally:
        if llm:llm.close()
    return bank


def matched(s,version):
    assert version in VIEWS
    out=[]
    for x in assign(s)["rows"]:
        variant=version if version!=EDIT else EVERY if x["amended"] else OFF
        if x["view"]==variant:out.append(x)
    assert len(out)*2==len(assign(s)["rows"])
    return out


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("task",choices=("design",*NAMES,*PASSES))
    p.add_argument("step",nargs="?",choices=("prepare","judge","verify"))
    p.add_argument("--physical",type=int,choices=(0,1))
    opt=p.parse_args()
    with enter(opt.task):
        if opt.task=="design":print(register(True)["eligibility"])
        elif opt.task in NAMES:ingest_more(opt.task,opt.physical)
        elif opt.step=="prepare":
            z=assign(opt.task)
            print({k:z[k]for k in ("counts","hits","edits")})
        else:
            assert opt.step in ("judge","verify")
            if opt.step=="verify":assert all(answers(opt.task,m).exists()for m in JOBS)
            print(len(judge(opt.task,opt.physical)))
