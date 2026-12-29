"""One eligible passage per dated query. Reuse the fixed reader and previous training-only replies."""
from dated_fit import *
import stable_reader as sr
import fresh_queries as lag
import position_read as shifted

DIR_DB=CAL_CACHE/"index"
FILE_DB=DIR_DB/"vectors.sqlite"
SOURCE_DB=DIR_DB/"source.json"
SUFFIX="dated_queries"
VECTOR_MARK=DIR_DB/(SUFFIX+"_dev.json")
READSET=CALRUN/"requests.json"


@contextmanager
def clone(build=False):
    assert MADE.exists()
    source=sr.DB_STABLE
    plan=dict(original=sha(source),generation=sha(MADE),code=sha(Path(__file__)),base=sha(sr.V_MARK))
    if not SOURCE_DB.exists():
        assert build and not Path(str(source)+"-wal").exists()
        DIR_DB.mkdir(exist_ok=True,parents=True)
        if not FILE_DB.exists():shutil.copyfile(source,FILE_DB)
        assert sha(FILE_DB)==plan["original"]
        publish(SOURCE_DB,plan)
    assert read(SOURCE_DB)==plan
    with patch.multiple(embed,DB=FILE_DB,INDEX=DIR_DB,items=updates):
        try:
            clear()
            yield
        finally:clear()


def updates(tag,phase):
    assert tag==SUFFIX and phase=="dev"
    for r in calendar_questions():
        q=text_of(r)
        if q:yield formatted(q)


def vectors(device=None):
    with clone(device is not None):
        if not VECTOR_MARK.exists():
            hardware(device)  # ustc RTX 3090 physical 0/1 only -> logical 2/3, rechecked before the embedding load.
            embed.ingest(SUFFIX,"dev",device)
        seq=list(dict.fromkeys(code(q)for q in updates(SUFFIX,"dev")))
        entry=read(VECTOR_MARK)
        assert digest(seq)==entry["spec"]["ids"] and entry["spec"]["model"]==EMB.name
        check=sha256()
        for u in seq:check.update(vector_table()[u].tobytes())
        assert entry["hash"]==check.hexdigest()
        return len(seq),entry["new"]


def assign_timed():
    prior={}
    for x in lag.delayed_plan()["records"]:
        k=x["id"],x["search"]
        identity=x["uid"],x["checksum"]
        if k in prior:assert prior[k]==identity
        prior[k]=identity
    ready=material_()["slots"]
    queries_={a["tag"]+"|"+a["id"]:a for a in calendar_questions()}
    out=[];checked=0
    with clone():
        for added in (True,False):
            with (expanded()if added else nullcontext()):
                for a in queries_.values():
                    t,i=a["task"],a["i"]
                    meta=calendar(t,B,i)
                    if bool(meta["changed"])!=added:continue
                    query=text_of(a)
                    row=rowmeta(t,B,i,a["tag"],query,a["topic"],a["status"])
                    assert row["id"]==a["id"]and a["cut"]==row["cut"]and row["end"]==a["end"]
                    info_=ready[a["id"]]
                    assert info_["last"]<a["cut"]==info_["cut"]
                    if row["uid"]:
                        assert valid(detail(row["uid"]),PLACES[t],a["cut"],a["end"])
                        assert row["published"]<=row["cut"]and (added or row["uid"]!=meta["doc"])
                    k=a["id"],query
                    if k in prior:
                        assert prior[k]==(row["uid"],row["checksum"])
                        checked+=1
                    out.append(dict(row,amended=added,new_doc=bool(row["uid"]and row["uid"]==meta["doc"]),
                            prefix=info_["history"],latest=info_["last"]))
    assert len(queries_)==len(out)==107*len(ALGOS)*len(SEEDS)
    return out,checked


@contextmanager
def reuse():
    # Prediction prompts and cited replies only. Previous utilities and scoring files are never model inputs.
    old=shifted.final_shifted()
    def cache(mode):
        assert mode==DYNAMIC
        return old
    with patch.object(sr,"complete",cache):yield


def binding_dated():
    return dict(model=REVISION,source=sha(MADE),vector=sha(VECTOR_MARK),archive=sha(ISSUES),input=sha(CHRON),
             documents=sha(SOURCE_DB),reader=sha(HERE/"stable_reader.py"),code=sha(Path(__file__)),
             credits=[sha(lag.output_(op))for op in JOBS],prompts=sha(lag.ACCESS_LOG),seed=SEED,
             permuted=[sha(shifted.rotated_file(op))for op in JOBS],menus=sha(shifted.WORK),
             max_tokens=LIMIT,temperature=0,top_p=1,system=digest(SYSTEM))


@lru_cache(maxsize=1)
def selected():
    spec=binding_dated()
    if not READSET.exists():
        t0=monotonic()
        vectors()
        rows,n=assign_timed()
        with reuse():items,jobs=sr.reader_stable(rows)
        # Only previously authorized series can have probabilities, for descriptive diagnostics after lock.
        allowed=set(registered()["use_labels"])
        assert all(r["task"]in allowed or not({"read","base"}&set(r["keys"]))for r in items)
        publish(READSET,dict(spec=spec,records=items,counts={m:len(g)for m,g in jobs.items()},
                 reproduced=n,utc=utc(),seconds=monotonic()-t0))
    v=read(READSET)
    assert v["spec"]==spec
    return v


def replies_(job):
    assert job in JOBS
    return CALRUN/(job+".json")


def read_dated(selection,device=None):
    assert READSET.exists()
    selected()
    # Shared reader checks the visible 3090 before loading. USTC maps physical 0/1 to logical 2/3.
    with reuse(),patch.multiple(sr,plan_stable=selected,response_=replies_,ASKED=READSET,RETAIN=CALRUN):
        return sr.read_new(selection,device)


@lru_cache(maxsize=1)
def checked_reader():
    assert all(replies_(j).exists()for j in JOBS)
    return read_dated(JOBS)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("step",choices=("embed","prepare",*JOBS,"verify"))
    p.add_argument("--physical",type=int,choices=(0,1))
    args=p.parse_args()
    with session_("reader_"+args.step):
        if args.step=="embed":print(vectors(args.physical))
        elif args.step=="prepare":
            note=selected()
            print(note["counts"],note["reproduced"])
        elif args.step=="verify":print(len(checked_reader()))
        else:print(len(read_dated([args.step],args.physical)))
