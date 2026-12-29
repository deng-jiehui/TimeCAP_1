"""Replay unchanged search questions on a separate index of additional, historically stamped reports."""
from backfill_corpus import *
from collections import defaultdict
import news_rank,news_reader
from contextlib import contextmanager
import shutil

REVISED_INDEX=LOCAL/"retrieval"
REVISED_VECTORS=REVISED_INDEX/"vectors.sqlite"
STAMP=REVISED_INDEX/"inherited.json"
VECTOR_RECEIPT=REVISED_INDEX/"issues_dev.json"
ASSIGN=FOLLOWUP/"requests.json"


def report_(k):
    return volume()["catalogue"].get(k)or full(k)


def edition_spans(k):
    if k not in volume()["sections"]:return spans(k)
    text=report_(k)["body"]
    return [(a,b,text[a:b])for a,b in volume()["sections"][k]]


def union(t,s,i):
    assert s==CHANNEL
    uid=str(data(t,s)["ids"][i])
    entries=all_keys(t,s,i)+volume()["calendar"][uid]
    assert len(set(entries))==len(entries)
    return sorted(entries,key=lambda k:report_(k)["ts"],reverse=True)


def additional(*_):
    for k,d in volume()["catalogue"].items():
        yield semantic(d)
        for a,b,chunk in edition_spans(k):yield chunk


@contextmanager
def private(create=False):
    # Never add these inputs to the main experiment's SQLite index.
    note=dict(original=sha(manifest(CHANNEL)),archive=sha(manifest("archive")),backfill=sha(DOC_RECEIPT))
    if create and not STAMP.exists():
        REVISED_INDEX.mkdir(exist_ok=True,parents=True)
        assert not Path(str(VECTORS)+"-wal").exists()
        if not REVISED_VECTORS.exists():shutil.copyfile(VECTORS,REVISED_VECTORS)
        assert sha(REVISED_VECTORS)==sha(VECTORS)
        publish(STAMP,dict(note=note,starting=sha(VECTORS)))
    assert read(STAMP)["note"]==note
    with patch.multiple(embed,INDEX=REVISED_INDEX,DB=REVISED_VECTORS,items=additional):
        try:
            vector_table.cache_clear()
            yield
        finally:vector_table.cache_clear()


def vectors_(physical):
    with private(True):
        if not VECTOR_RECEIPT.exists():
            # Verified physical 0/1 on ustc map to CUDA 2/3, both RTX 3090.
            assert physical in (0,1)
            embed.ingest("issues","dev",physical)
        confirm_index()


def confirm_index():
    doc=read(VECTOR_RECEIPT)
    hashed=list(dict.fromkeys(code(a)for a in additional()))
    assert doc["spec"]["ids"]==digest(hashed) and doc["spec"]["model"]==EMB.name
    check_=sha256()
    for k in hashed:check_.update(vector_table()[k].tobytes())
    assert check_.hexdigest()==doc["hash"]
    print("Private index checked",len(hashed),flush=True)


def clear():
    for f in (paragraph,semantic_vec,ranking):f.cache_clear()


@contextmanager
def expanded():
    with private(),patch.multiple(news_rank,all_keys=union,full=report_,spans=edition_spans), \
       patch.object(news_reader,"full",report_):
        try:
            clear()
            yield
        finally:clear()


def setup_():
    return dict(program=sha(Path(__file__)),data=sha(DOC_RECEIPT),index=sha(VECTOR_RECEIPT),
        cohort=sha(rawfile(CHANNEL)),question=sha(HERE/"news_rank.py"),mode="same query; change available bodies only",
        original={v:sha(jobfile(CHANNEL,v))for v in JOBS},clock="second training only",target=False,
        seed=SEED,tokens=LIMIT,temperature=0,top_p=1.,model=REVISION)


def compile_diagnostic(entries):
    bank=all_replies(CHANNEL)
    tasks=defaultdict(dict)
    indexed=[]
    with expanded():
        for a in entries:
            keys={}
            for k,(msg,n)in unit_jobs(a):
                if k not in ("quote","answer"):continue
                h=Model.key(msg,n)
                if h not in bank:tasks["score" if n else "quote"][h]=(msg,n)
                keys[k]=h
            indexed.append(dict(a,keys=keys))
    return indexed,{k:tasks[k]for k in JOBS}


def build():
    verify_appendix()
    checked("archive")
    checked(CHANNEL)
    check_source()
    if not ASSIGN.exists():
        start=monotonic()
        rows=confirm(CHANNEL)["rows"]
        entries=[];options=volume()["calendar"]
        with private():
            confirm_index()
            # Confirm that copying the index changes NO original assignment.
            clear()
            for r in rows:
                source=hit(r["task"],CHANNEL,r["i"],r["query"])
                assert source==(r["uid"],r["slot"])
            clear()
        with expanded():
            for r in rows:
                t,i=r["task"],r["i"]
                y=rowmeta(t,CHANNEL,i,r["route"],r["query"],r["topic"],r["status"])
                assert all(y[k]==r[k]for k in ("id","cut","end","route","status","query","topic"))
                assert not y["uid"] or y["published"]<=r["cut"]
                if not options[r["id"]]:assert y["uid"]==r["uid"]and y["slot"]==r["slot"]
                if y["uid"]==r["uid"]:assert y["checksum"]==r["checksum"]
                entries.append(y|dict(prior_doc=r["uid"],prior_slot=r["slot"],prior_keys=r["keys"],
                     choices=len(options[r["id"]]),hit_extra=y["uid"]in options[r["id"]]))
        assigned,tasks=compile_diagnostic(entries)
        for x in assigned:
            if x["uid"]==x["prior_doc"]:assert all(x["prior_keys"][k]==v for k,v in x["keys"].items())
        assert len(assigned)==len(rows)==749
        publish(ASSIGN,dict(spec=setup_(),rows=assigned,added=sum(r["hit_extra"]for r in assigned),
           changed=sum(r["uid"]!=r["prior_doc"]for r in assigned),counts={k:len(v)for k,v in tasks.items()},
           publishers=dict(Counter(r["source"]for r in assigned if r["hit_extra"])),seconds=monotonic()-start,utc=utc()))
    v=read(ASSIGN)
    assert v["spec"]==setup_()
    return v


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("vectors","prepare","verify"))
    p.add_argument("--physical",type=int,choices=(0,1))
    opt=p.parse_args()
    with (FOLLOWUP/(opt.mode+".lock")).open("a+")as handle:
        flock(handle,LOCK_EX|LOCK_NB)
        if opt.mode=="vectors":vectors_(opt.physical)
        else:
            if opt.mode=="verify":assert ASSIGN.exists()
            note=build()
            print({k:note[k]for k in ("added","changed","publishers","counts")})
