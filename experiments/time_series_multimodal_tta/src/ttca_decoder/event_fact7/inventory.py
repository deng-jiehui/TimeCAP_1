"""Build a compact immutable view of the archive for the two permitted early phases."""
from fact_base import *
from newsroom import national,market_text,weather_text,PAGES,RAW,LOCAL,SOURCE_TEXT
from measurements import summary,surveillance,INDICATORS,STATIONS,AIR
from release_index import options as original,CATALOGUE
from passages import sections,readable
from editions import STACKS
from embed import EMB
from argparse import ArgumentParser
from hashlib import sha256

FILES=FACTS/"inventory"
MANUAL=FILES/"complete.json"
RAW_DOCS=COLD/"attached.json.gz"
PLAIN=FILES/"intervals.json"
FAMILIES=("media","medical","stations")
ADDED=SOURCE_TEXT+INDICATORS


def path(name):return COLD/(name+".json.gz")


def seal(x,name):
    s=json.dumps(x,separators=(",",":"),allow_nan=False,ensure_ascii=False).encode()
    save(name,gzip.compress(s,compresslevel=3,mtime=0))
    return sha(name)


def bindings(group):
    if group=="media":return dict(source=sha(PAGES),raw=sha(LOCAL),codes=code_hash("newsroom","archives"))
    if group=="medical":return dict(editions=sha(STACKS),codes=code_hash("measurements"))
    if group=="stations":
        return dict(sites={k:sha(STATIONS/(k+"_surface.json")) for k in sum(AIR.values(),[])},codes=code_hash("measurements"))
    raise KeyError(group)


def generate(group,audit):
    if group=="media":docs=list(national(audit))
    for t in TASKS:
        z=view(t)
        batches=[]
        if group=="media":
            if PLACES[t]:batches.append(weather_text(t,z,audit))
            elif t.startswith("finance"):batches.append(market_text(t,z,docs))
        if group=="medical" and t.startswith("health"):batches.append(surveillance(t,z,audit))
        if group=="stations" and t in AIR:batches.append(summary(t,z,audit))
        for batch in batches:
            for i,d in batch:
                assert 0<d["ts"]<=z["times"][i] and d["source"] in ADDED
                yield t,int(i),d


def write(group):
    note=FILES/(group+".json")
    if note.exists():
        assert read(note)["bindings"]==bindings(group) and read(note)["sha"]==sha(path(group))
        return
    assert not MANUAL.exists()
    start=monotonic()
    stats=Counter()
    rows=list(generate(group,stats))
    saved=seal(rows,path(group))
    counts=Counter({k:len({d["uid"] for _,_,d in rows if d["source"]==k})for k in ADDED})
    publish(note,dict(sha=saved,n=len(rows),report=dict(stats),distinct=dict(counts),bindings=bindings(group),
            seconds=monotonic()-start,utc=utc()))
    print(utc(),group,stats,len(rows),counts,flush=True)


def refs():
    return dict(upstream=sha(CATALOGUE),inputs={g:sha(FILES/(g+".json")) for g in FAMILIES},
       model=EMB.name,locked=sealed_versions(),codes=code_hash("fact_base","inventory","newsroom","measurements"))


def assemble():
    catalog={}
    groups={t:[list(original(t,i)) for i in range(len(view(t)["ids"]))] for t in TASKS}
    for group in FAMILIES:
        write(group)
        for t,i,d in json.loads(gzip.decompress(path(group).read_bytes())):
            if not any(doc["content"]==d["content"] for doc in groups[t][i]):groups[t][i].append(d)
    keyed={}
    for t,orders in groups.items():
        check(orders,t,view(t))
        keyed[t]=[]
        for rows in orders:
            ids=[]
            for d in sorted(rows,key=lambda v:(v["ts"],v["uid"]),reverse=True):
                assert d["content"]==sha256(d["body"].encode()).hexdigest()
                key=d["uid"]
                if key in catalog:assert catalog[key]==d
                catalog[key]=d
                ids.append(key)
            keyed[t].append(ids)
    return keyed,catalog


def complete():
    if MANUAL.exists():
        bank()
        return
    start=monotonic()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(EMB,local_files_only=True)
    groups,documents=assemble()
    added={key for key,d in documents.items() if d["source"] in ADDED}
    parts={}
    for key in sorted(added):
        d=documents[key]
        if not readable(d):continue
        parts[key]=[(i,j) for i,j,_ in sections(tok,d["body"])]
    publish(PLAIN,dict(intervals=parts))
    body=seal(dict(groups=groups,entries=documents),RAW_DOCS)
    coverage=[]
    for t in TASKS:
        for phase in STAGES:
            ids=[groups[t][j] for j in points(t,phase)]
            old=[[k for k in v if k not in added]for v in ids]
            for name,g in [("earlier",old),("expanded",ids)]:
                coverage.append(dict(phase=phase,task=t,catalog=name,n=len(g),any=sum(bool(v) for v in g),
                     multiple=sum(len(v)>1 for v in g),records=sum(map(len,g)),
                     prose=sum(any(readable(documents[k]) for k in v) for v in g),
                     added=sum(any(k in added for k in v)for v in g)))
    receipt=table(FILES/"coverage.csv",coverage)
    counts=Counter(documents[k]["source"] for k in sorted(added))
    publish(MANUAL,dict(inputs=refs(),sha=body,total=len(documents),added=dict(counts),intervals=sha(PLAIN),
      texts=len(parts),chunks=sum(map(len,parts.values())),coverage=receipt,seconds=monotonic()-start,utc=utc()))
    print(utc(),"frozen inventory",len(documents),len(added),counts,flush=True)


@lru_cache(maxsize=1)
def bank():
    manifest=read(MANUAL)
    assert manifest["inputs"]==refs() and manifest["sha"]==sha(RAW_DOCS)
    assert manifest["intervals"]==sha(PLAIN)
    item=json.loads(gzip.decompress(RAW_DOCS.read_bytes()))
    assert all(len(item["groups"][t])==parts(t)[1].stop for t in TASKS)
    return item["groups"],item["entries"]


def doc(uid):return bank()[1][uid]


def listing(t,i,extended=True):
    assert 0<=i<parts(t)[1].stop
    return tuple(key for key in bank()[0][t][i] if extended or doc(key)["source"] not in ADDED)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("actions",nargs="+",choices=(*FAMILIES,"build"))
    for job in cli.parse_args().actions:
        if job=="build":complete()
        else:write(job)
