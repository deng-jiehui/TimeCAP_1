"""Immutable historical catalogue. Every variant gets the same as-of eligible documents."""
from records import *
from signals import other
from airwire import air,wire
from news import corpus,reports,health,Dated,vintage
from download import DOWNLOADS,RAW as STORAGE
from stream_base import load
from scores import table
from collections import Counter
from collect_bodies import save
from raw_bodies import RAW,LOCAL
from registry import path
from editions import STACKS
from argparse import ArgumentParser
import gzip

SOURCES=("market_backfill","air_backfill","weekly","press","editions")
MODULES=("records.py","signals.py","airwire.py","news.py","build_bank.py","editions.py","stacks_ids.json")
BANK_INDEX=BANK/"origins.json"


def inputs():
    return dict(downloads={n:sha(DOWNLOADS/(n+".json")) for n in SOURCES},base=sha(SCREEN),
          records=sha(LOCAL),feeds={t:sha(path(t,False)) for t in TASKS},
          timing=sha(PAPER/"timing/metadata.json"),code={k:sha(HERE/k) for k in MODULES})


def audits():
    for name in SOURCES[:-1]:
        note=read(DOWNLOADS/(name+".json"))
        for key,sig in note["files"].items():
            p=(CACHE if name=="press" else STORAGE)/key
            assert sig==sha(p.with_suffix(".json"))
    assert read(DOWNLOADS/"air_backfill.json")["counts"]=={"ok":33}
    assert sha(RAW)==read(LOCAL)["sha256"]
    a=read(STACKS)
    assert a["code"]==sha(HERE/"editions.py") and a["index"]==sha(HERE/"stacks_ids.json")


def flat(d):
    keys=("source","kind","ts","uid","headline","url","begin","until","scope","content")
    return {k:d[k] for k in keys}


def collect():
    assert not os.getenv("CUDA_VISIBLE_DEVICES")
    if NOTE.exists():
        verify()
        return
    start=monotonic()
    audits()
    provenance=inputs()
    POOLS.mkdir(parents=True,exist_ok=True)
    log=[]
    digest_id=digest(provenance)
    archive,checks=corpus()
    print(utc(),"publications",len(archive),checks,flush=True)
    print(utc(),"weekly reports",len(vintage()),flush=True)
    clock=Dated(PAPER)
    books={}
    views={}
    info=[]
    for t in TASKS:
        z=load(t)
        groups=[[] for _ in z["ids"]]
        for generator in (air(t,z),other(t,z),reports(t,z,archive,clock),health(t,z)):
            for i,doc in generator:
                assert doc["content"]==sha256(doc["body"].encode()).hexdigest()
                if not any(d["content"]==doc["content"] for d in groups[i]):
                    groups[i].append(doc)
        check(groups,t,z)
        views[t]=[]
        for i,docs in enumerate(groups):
            row=[]
            for item in sorted(docs,key=lambda d:(d["ts"],d["uid"]),reverse=True):
                uid=item["uid"]
                if uid in books:assert item==books[uid]
                else:books[uid]=item
                row.append(uid)
            views[t].append(dict(id=str(z["ids"][i]),i=i,cut=int(z["times"][i]),end=int(z["end"][i]),eligible=row))
        for name,ix in (("fit",rows(t,"fit")),("cal",rows(t,"cal")),("review",rows(t,"review"))):
            a=[groups[i] for i in ix]
            count=Counter(d["kind"] for ds in a for d in ds)
            info.append(dict(task=t,period=name,n=len(ix),reads=sum(count.values()),at_least_two=sum(len(g)>=2 for g in a),
                one_event=sum(any(d["kind"]!="scheduled" for d in g) for g in a),
                two_events=sum(sum(d["kind"]!="scheduled" for d in g)>=2 for g in a),
                **{k:count[k] for k in ("incident","revision","market_change","calendar","surveillance_change",
                                       "bulletin","scheduled","news")}))
        print(utc(),t,info[-2],flush=True)
    dest=POOLS/(digest_id+".jsonl.gz")
    raw=b"".join((json.dumps(v,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode()
                    for _,v in sorted(books.items()))
    save(dest,gzip.compress(raw,compresslevel=3,mtime=0))
    publish(BANK_INDEX,dict(inputs=digest_id,views=views))
    table(BANK/"coverage.csv",info)
    table(BANK/"catalog.csv",[flat(v) for _,v in sorted(books.items())])
    publish(NOTE,dict(inputs=provenance,n=len(books),words=sum(len(d["body"].split()) for d in books.values()),
             index=sha(BANK_INDEX),data=sha(dest),kind=dict(Counter(x["kind"] for x in books.values())),
             issuer=dict(Counter(x["source"] for x in books.values())),file=dest.name,checks=checks,
             weekly_editions=len(vintage()),coverage=sha(BANK/"coverage.csv"),metadata=sha(BANK/"catalog.csv"),
             utc=utc(),seconds=monotonic()-start))
    verify()


def verify():
    info=read(NOTE)
    assert inputs()==info["inputs"] and sha(BANK_INDEX)==info["index"]
    assert sha(POOLS/info["file"])==info["data"] and sha(BANK/"coverage.csv")==info["coverage"]
    assert sha(BANK/"catalog.csv")==info["metadata"]
    print(utc(),"bank verified",info["n"],info["kind"],flush=True)


@lru_cache(maxsize=1)
def archive():
    meta=read(NOTE)
    path=POOLS/meta["file"]
    assert sha(path)==meta["data"] and sha(BANK_INDEX)==meta["index"]
    with gzip.open(path,"rt") as f:docs={d["uid"]:d for d in map(json.loads,f)}
    assert len(docs)==meta["n"]
    return docs,read(BANK_INDEX)["views"]


@lru_cache(maxsize=7)
def candidates(t):
    docs,views=archive()
    data=[]
    z=load(t)
    for i,v in enumerate(views[t]):
        assert v["i"]==i and v["id"]==z["ids"][i] and v["cut"]==z["times"][i] and v["end"]==z["end"][i]
        data.append([docs[k] for k in v["eligible"]])
    check(data,t,z)
    return data


def rehearsal():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    # Same bulletin and target; changing only the region or interval must cause rejection.
    sample=card("A","revision",300,"urn:test","update","report","text",[2.],[1.],
                scope="A",begin=400,until=500)
    assert valid(sample,"A",350,450)
    assert not any((valid(sample,"B",350,450),valid(sample,"A",350,400),valid(sample,"A",500,550),
                    valid(sample,"A",250,450)))
    for t in TASKS:
        z=load(t)
        grouped=[[] for _ in z["ids"]]
        for i,d in (*air(t,z),*other(t,z)):grouped[i].append(d)
        check(grouped,t,z)
        print(utc(),t,Counter(d["kind"] for group in grouped for d in group),flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--check",action="store_true")
    rehearsal() if cli.parse_args().check else collect()
