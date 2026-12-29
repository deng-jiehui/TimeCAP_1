"""Use the same eligible training archive and one-hit retrieval for each fitted question policy."""
from question_stability import *

DB_STABLE=R_CACHE/"vectors.sqlite"
TOKEN=R_CACHE/"inventory.json"
ACTION="stability"
V_MARK=R_CACHE/(ACTION+"_dev.json")
ASKED=RETAIN/"reads.json"


def samples(tag,split_):
    assert tag==ACTION and split_=="dev"
    for a in authored():
        if text_of(a):yield formatted(text_of(a))


@contextmanager
def inventory(build=False):
    # Isolate added embeddings. Do not modify the edition or main index, questions or reading caches.
    assert WRITTEN.exists()
    origin=dict(source=sha(MIRROR),new=sha(WRITTEN),code=sha(Path(__file__)),design=sha(CONFIGURE))
    if not TOKEN.exists():
        assert build and not Path(str(MIRROR)+"-wal").exists()
        R_CACHE.mkdir(exist_ok=True,parents=True)
        if not DB_STABLE.exists():shutil.copyfile(MIRROR,DB_STABLE)
        assert sha(DB_STABLE)==origin["source"]
        publish(TOKEN,origin)
    assert read(TOKEN)==origin
    with patch.multiple(embed,DB=DB_STABLE,INDEX=R_CACHE,items=samples):
        try:
            clear()
            yield
        finally:clear()


def vectors_stable(physical=None):
    with inventory(physical is not None):
        if not V_MARK.exists():
            assert physical in (0,1)
            # Shared embedding code checks RTX 3090, ustc physical 0/1 -> logical 2/3. Never switch models.
            hardware(physical)
            embed.ingest(ACTION,"dev",physical)
        keys=list(dict.fromkeys(code(a)for a in samples(ACTION,"dev")))
        note=read(V_MARK)
        assert note["spec"]["ids"]==digest(keys) and note["spec"]["model"]==EMB.name
        sig=sha256()
        for key in keys:sig.update(vector_table()[key].tobytes())
        assert sig.hexdigest()==note["hash"]
        return len(keys),note["new"]


def choose_first():
    base=top_rows(B)
    controlled={(r["id"],r["query"]):(r["uid"],r["checksum"])for r in base.values()}
    output=[];reused=0
    # Dispatch to the very same ranker. Only the timestamped inventory differs by original amendment status.
    with inventory():
        for amended in (False,True):
            with (expanded()if amended else nullcontext()):
                for a in authored():
                    t,i=a["task"],a["i"]
                    when=calendar(t,B,i)
                    assert a["id"]==str(data(t,B)["ids"][i])
                    if bool(when["changed"])!=amended:continue
                    q=text_of(a)
                    z=rowmeta(t,B,i,a["tag"],q,a["topic"],a["status"])
                    k=(a["id"],q)
                    if k in controlled:
                        assert controlled[k]==(z["uid"],z["checksum"])
                        reused+=1
                    if z["uid"]:
                        assert z["published"]<=z["cut"]and valid(detail(z["uid"]),PLACES[t],z["cut"],z["end"])
                        assert amended or z["uid"]!=when["doc"]
                    output.append(dict(z,new_doc=bool(z["uid"]and z["uid"]==when["doc"]),amended=amended))
    order={(r["id"],r["tag"]):i for i,r in enumerate(authored())}
    assert len(output)==len(order)==len(PLANS)*len(SEEDS)*107
    output.sort(key=lambda r:order[r["id"],r["route"]])
    return output,reused


def reader_stable(entries):
    old=complete(DYNAMIC)
    work={j:{}for j in JOBS}
    rows=[]
    allowed=registered()["use_labels"]
    with expanded():
        for x in entries:
            keys={}
            for c,(msg,n)in unit_jobs(x):
                if c not in ("answer","quote")and x["task"]not in allowed:continue
                k=Model.key(msg,n)
                keys[c]=k
                if k not in old:work["score" if n else "quote"][k]=msg,n
            rows.append(dict(x,keys=keys))
    return rows,work


def read_spec():
    return dict(source=sha(WRITTEN),terms=sha(CONFIGURE),program=sha(Path(__file__)),vectors=sha(V_MARK),
        catalog=sha(TOKEN),archive=sha(ISSUES),old=[sha(cache_path(DYNAMIC,j))for j in JOBS],
        program_keys={k:sha(HERE/(k+".py"))for k in ("choice_reader","news_reader","news_rank","edition_replay")},
        prompts=sha(QUERIES),seed=SEED,revision=REVISION,limit=LIMIT,system=digest(SYSTEM),temperature=0,top_p=1)


@lru_cache(maxsize=1)
def plan_stable():
    spec=read_spec()
    if not ASKED.exists():
        start=monotonic()
        vectors_stable()
        records,count=choose_first()
        rows,work=reader_stable(records)
        publish(ASKED,dict(spec=spec,records=rows,counts={k:len(v)for k,v in work.items()},
              statuses=dict(Counter(v["status"]for v in rows)),reused=count,utc=utc(),seconds=monotonic()-start))
    note=read(ASKED)
    assert spec==note["spec"]
    return note


def response_(job):
    assert job in JOBS
    return RETAIN/(job+".json")


def read_new(selection,device=None):
    assert ASKED.exists()
    note=plan_stable()
    rows,work=reader_stable(note["records"])
    assert rows==note["records"]and {k:len(v)for k,v in work.items()}==note["counts"]
    bank=complete(DYNAMIC).copy()
    for job in selection:
        dest=response_(job)
        jobs=work[job]
        spec=dict(source=sha(ASKED),role=job)
        if not dest.exists():
            t0=monotonic()
            model=None
            if jobs:
                assert device in (0,1)
                hardware(device)  # USTC RTX 3090 only. Launcher maps physical GPU 0/1 to logical 2/3.
                model=Model(RETAIN/(job+".sqlite"),device)
                try:result=model.run("stability "+job,list(jobs.values()))
                finally:model.close()
                assert list(jobs)==[h for h,v in result]
                values=dict(result)
            else:values={}
            validate_values(values,jobs)
            publish(dest,dict(spec=spec,values=values,device=model.device if model else None,seconds=monotonic()-t0,utc=utc()))
        y=read(dest)
        assert y["spec"]==spec and set(bank).isdisjoint(y["values"])
        validate_values(y["values"],jobs)
        bank.update(y["values"])
    return bank


@lru_cache(maxsize=1)
def completed_stable():
    assert all(response_(m).exists()for m in JOBS)
    return read_new(JOBS)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("op",choices=("embed","prepare",*JOBS,"verify"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    args=cli.parse_args()
    with exclusive("reader_"+args.op):
        if args.op=="embed":print(vectors_stable(args.physical))
        elif args.op=="prepare":
            z=plan_stable()
            print(z["counts"],z["statuses"],z["reused"])
        elif args.op=="verify":print(len(completed_stable()))
        else:print(len(read_new([args.op],args.physical)))
