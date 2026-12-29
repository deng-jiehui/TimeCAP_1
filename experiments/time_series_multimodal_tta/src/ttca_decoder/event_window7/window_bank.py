"""Shared archive with two alternate views of the same raw data, never two readings for one arm."""
from meters import *
from inventory import seal
from passages import readable,sections
from embed import EMB
from records import check
SIZE=("fixed","asked")


def inputs():
    return dict(scope=scope(),parent=sha(MANUAL),press=sha(PRESS),code={x:sha(WINDOW_CODE/(x+".py"))
        for x in ("window_bank","statements","meters")},stations={p:sha(STATIONS/(p+"_surface.json"))
        for p in sum(AIR.values(),[])},max_age_days=14,availability_lag_seconds=1800)


def gather(t,phase,kind,store,audit):
    v=view(t)
    batches=[[] for _ in v["ids"]]
    for i in points(t,phase):
        q=phrase_at(t,phase,i)
        base=default(t,i)
        w=base if kind=="fixed" else hours(q,base)
        meter=measure(t,i,w)
        old=[doc(k) for k in listing(t,i)]
        fresh=[*releases_at(t,i)]+([meter] if meter else [])
        for d in fresh:
            key=d["uid"]
            assert key not in bank()[1] and (key not in store or store[key]==d)
            store[key]=d
        batch=batches[i]=sorted(old+fresh,key=lambda d:(d["ts"],d["uid"]),reverse=True)
        audit.append(dict(task=t,phase=phase,id=str(v["ids"][i]),variant=kind,n_old=len(old),n=len(batch),
            new=len(fresh),meter=int(bool(meter)),request=int(bool(q)),amount=int(bool(MEASURE_NEEDED.search(q))),
            horizon=base,hours=w,changed=int(base!=w),query=q,sources=" | ".join(d["source"] for d in fresh)))
    check(batches,t,v)
    return {str(i):[d["uid"] for d in batches[i]] for i in points(t,phase)}


def build():
    if CATALOG.exists():return read(CATALOG)
    begin=monotonic()
    assert not LOCKED.exists() and not COMPLETE.exists()
    test()
    store={}
    audit=[]
    lookup={t:{p:{kind:gather(t,p,kind,store,audit) for kind in SIZE}for p in STAGES}for t in TASKS}
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(EMB,local_files_only=True)
    sections_={k:[(a,b) for a,b,_ in sections(tok,v["body"])] for k,v in store.items() if readable(v)}
    for k,v in store.items():assert sha256(v["body"].encode()).hexdigest()==v["content"]
    contents=seal(dict(store=store,lookup=lookup,intervals=sections_),MEASURE)
    counts=Counter(d["source"] for d in store.values())
    publish(CATALOG,dict(inputs=inputs(),sha=contents,sources=dict(counts),total=len(store),
           articles=len(sections_),sections=sum(map(len,sections_.values())),utc=utc(),seconds=monotonic()-begin,
           audit=table(RESULTS/"access.csv",audit)))
    print(utc(),"new records",counts)


@lru_cache(maxsize=1)
def extra():
    note=read(CATALOG)
    assert note["inputs"]==inputs() and note["sha"]==sha(MEASURE) and note["audit"]==sha(RESULTS/"access.csv")
    return json.loads(gzip.decompress(MEASURE.read_bytes()))


def all_doc(k):
    add=extra()["store"]
    return add[k] if k in add else doc(k)


def pool(t,i,phase,kind):
    return extra()["lookup"][t][phase][kind][str(i)]


def check_catalog():
    for t in TASKS:
        for p in STAGES:
            for i in points(t,p):
                normalized=[]
                for kind in SIZE:
                    u=pool(t,i,p,kind)
                    assert set(listing(t,i))<=set(u)
                    normalized.append([k for k in u if all_doc(k)["source"]!=METER])
                assert normalized[0]==normalized[1]
    print("verified",len(extra()["store"]))


if __name__=="__main__":
    build()
    check_catalog()
