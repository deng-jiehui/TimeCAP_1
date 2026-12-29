"""One shared retrieval and 9B citation protocol for both arms of the training-only query repair."""
from learn_reask import *


def assign_path(s):return LESSONS/(s+"_requests.json")


def result_path(s,m):return LESSONS/(s+"_"+m+".json")


def index_note(s):return LEARN_INDEX/(s+"_dev.json")


def program(s):
    return dict(registration=sha(RULE),library=sha(LIB),annex=sha(EXTRA_NOTE),phase=s,code=sha(Path(__file__)),
           study=sha(DRAFTS),model=REVISION,temperature=0.,top_p=1.,seed=SEED,limit=LIMIT,
           reader=sha(HERE/"news_reader.py"),ranking=sha(HERE/"news_rank.py"),judge=sha(HERE/"retrieval_credit.py"))


@lru_cache(maxsize=2)
def proposed(s):
    assert s in EPOCHS
    if s==TRAIN:return drafts()
    from lesson_fit import transfers
    return transfers()


def items_(s,_):
    for z in proposed(s):
        q=text_of(z)
        if q:yield formatted(q)


def reset():
    for f in (vector_table,paragraph,semantic_vec,ranking):f.cache_clear()


@contextmanager
def local_index(create=False):
    note=dict(base=sha(VECTORS),source=sha(RULE),q=sha(DRAFTS))
    if not ORIGIN.exists():
        assert create and not Path(str(VECTORS)+"-wal").exists()
        LEARN_INDEX.mkdir(exist_ok=True,parents=True)
        if not NEW_DB.exists():shutil.copyfile(VECTORS,NEW_DB)
        assert sha(NEW_DB)==note["base"]
        publish(ORIGIN,note)
    assert read(ORIGIN)==note
    with patch.multiple(embed,INDEX=LEARN_INDEX,DB=NEW_DB,items=items_):
        try:
            reset()
            yield
        finally:reset()


def vectorize(s,device=None):
    assert proposed(s)
    with local_index(device is not None):
        if not index_note(s).exists():
            # Only authorized ustc physical 0/1 -> logical 2/3. The shared ingest checks card and occupancy.
            assert device in (0,1)
            embed.ingest(s,"dev",device)
        ids=list(dict.fromkeys(code(z)for z in items_(s,"dev")))
        a=read(index_note(s))
        assert a["spec"]["ids"]==digest(ids) and a["spec"]["model"]==EMB.name
        acc=sha256()
        for k in ids:acc.update(vector_table()[k].tobytes())
        assert acc.hexdigest()==a["hash"]
    return len(ids)


def bank(s):
    known=all_replies(s)
    # Never read downstream prompts to populate the first-stage cache.
    if s==TRANSFER:
        for m in JOBS:
            more=read(result_path(TRAIN,m))["values"]
            assert all(k not in known or known[k]==v for k,v in more.items())
            known.update(more)
    return known


def work_items(s,rows):
    jobs={m:{}for m in JOBS}
    seen=bank(s)
    out=[]
    for r in rows:
        keys={}
        for name,(text,n)in unit_jobs(r):
            if name not in ("quote","answer"):continue
            h=Model.key(text,n)
            if h not in seen:jobs["score" if n else "quote"][h]=(text,n)
            keys[name]=h
        out.append(dict(r,keys=keys))
    assert not set(jobs["score"]).intersection(jobs["quote"])
    return out,jobs


@lru_cache(maxsize=2)
def request(s):
    rows=proposed(s)
    vectorize(s)
    path=assign_path(s)
    spec=dict(program=program(s),ids=digest(rows),index=sha(index_note(s)),database=sha(ORIGIN))
    if not path.exists():
        start=monotonic()
        with local_index():
            plans=[]
            for j,row in enumerate(rows):
                item=rowmeta(row["task"],s,row["i"],row["tag"],text_of(row),row["topic"],row["status"])
                assert item["id"]==row["id"] and item["cut"]==row["cut"]
                if item["uid"]:
                    assert item["published"]<=row["cut"] and item["uid"]in all_keys(row["task"],s,row["i"])
                plans.append(dict(item,seq=j))
        assigned,jobs=work_items(s,plans)
        publish(path,dict(spec=spec,rows=assigned,counts={m:len(v)for m,v in jobs.items()},
            seconds=monotonic()-start,utc=utc()))
    saved=read(path)
    assert saved["spec"]==spec
    return saved


def bundle(s,m):
    return dict(record=sha(assign_path(s)),mode=m,program=program(s),base=sha(jobfile(s,m)),system=digest(SYSTEM))


def review(s,device=None):
    plan=request(s)
    rows,jobs=work_items(s,plan["rows"])
    assert rows==plan["rows"]
    llm=None
    values=bank(s)
    try:
        for m,calls in jobs.items():
            assert len(calls)==plan["counts"][m]
            p=result_path(s,m)
            if not p.exists():
                start=monotonic()
                if calls and llm is None:
                    assert device in (0,1)
                    hardware(device)  # ustc 0/1 -> 2/3. Refuse any other device before loading.
                    llm=Model(LESSONS/(s+"_reader.sqlite"),device)
                out=llm.run(s+" lesson "+m,list(calls.values()))if calls else []
                assert [x for x,_ in out]==list(calls)
                publish(p,dict(spec=bundle(s,m),values=dict(out),utc=utc(),device=llm.device if calls else None,
                                seconds=monotonic()-start))
            result=read(p)
            assert result["spec"]==bundle(s,m) and result["values"].keys()==calls.keys()
            for k,(_,n) in calls.items():
                v=result["values"][k]
                if n:assert n==len(v)==3 and abs(sum(v)-1.)<1.e-7 and min(v)>0
                else:assert isinstance(v,str)
                values[k]=v
    finally:
        if llm is not None:llm.close()
    return [dict(r,**info(r,values))for r in rows]


def reason(old,new,original,draft):
    if draft["status"]!="search":return draft["status"]
    if not new["uid"]:return "empty"
    if old["uid"]!=new["uid"]:return "record"
    if old["slot"]!=new["slot"] or old["checksum"]!=new["checksum"]:return "excerpt"
    if set(re.findall(r"\d+",draft["raw"]))-set(re.findall(r"\d+",old["query"])):return "new_numeral"
    if not new["accepted"]:return "unsupported"
    if new["relevance"]<=original["relevance"]:return "weak"
    return "replace"


CORRECTIONS=LESSONS/"substitutions.json"


@lru_cache(maxsize=1)
def corrections():
    rows=review(TRAIN)
    proposals=drafts()
    sources=register()
    cache=all_replies(TRAIN)
    pairs=pair_for(TRAIN,PRIZE,SEEDS[0])
    spec=dict(requests=sha(assign_path(TRAIN)),program=program(TRAIN),source=digest(pairs),
              original=sha(preference_file(TRAIN)),scores={m:sha(result_path(TRAIN,m))for m in JOBS})
    if not CORRECTIONS.exists():
        selected={m:{}for m in REFORM}
        events=[]
        for draft,row in zip(proposals,rows,strict=True):
            old,locations=sources[draft["request"]]
            original=info(old,cache)
            assert not original["accepted"] and qkey(old)==(draft["id"],draft["original"])
            action=reason(old,row,original,draft)
            if any(pairs[x]["rejected"]==draft["raw"] for x in locations):action="tied"
            method=draft["tag"]
            if action=="replace":
                for j in locations:
                    assert str(j)not in selected[method] and pairs[j]["first"]==row["uid"]
                    selected[method][str(j)]=draft["raw"]
            events.append(dict(id=row["id"],method=method,route=old["route"],n=len(locations),decision=action,
                before=original["relevance"],after=row["relevance"],verified=row["accepted"],
                same=old["uid"]==row["uid"],identical=old["checksum"]==row["checksum"]))
        manifest=table(LESSONS/"replacements.csv",events)
        publish(CORRECTIONS,dict(spec=spec,substitutions=selected,table=manifest,utc=utc()))
    q=read(CORRECTIONS)
    assert q["spec"]==spec and q["table"]==sha(LESSONS/"replacements.csv")
    return q["substitutions"]


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("s",choices=EPOCHS)
    cli.add_argument("job",choices=("vectors","assign","judge","check","pairs"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    a=cli.parse_args()
    with enter("replay"):
        if a.job=="vectors":print(vectorize(a.s,a.physical))
        elif a.job=="assign":print(request(a.s)["counts"])
        elif a.job=="pairs":
            assert a.s==TRAIN
            print({k:len(v)for k,v in corrections().items()})
        else:
            if a.job=="check":assert all(result_path(a.s,m).exists()for m in JOBS)
            print(len(review(a.s,a.physical)))
