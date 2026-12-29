"""The prior catalog did not return a heading on some dates, so no rewrite was attempted.
Use the original free request for both the lookback (if explicit) and text ranking.
"""
from window_vectors import *
from catalog_search import first
from clock_query import queries
import window_vectors as old
import window_bank as previous

UPDATE=RESULTS/"initial_requests.json"
MORE=WORKSPACE/"initial_requests.json.gz"
ADDED=VECS/"first_windows_dev.json"


def query(t,phase,i):
    r=queries(t,phase)[i]
    if r["status"]=="no_candidate":return first(t,i,phase)
    return r["query"] if r["status"]=="search" else ""


def complete():
    if UPDATE.exists():return
    assert not COMPLETE.exists() and not LOCKED.exists()
    validate()
    keys={}
    docs={}
    entries=[]
    for t in TASKS:
        for p in STAGES:
            for i in points(t,p):
                q=query(t,p,i)
                if q==phrase_at(t,p,i):continue
                chosen=hours(q,default(t,i))
                tag=f"{t}:{p}:{i}"
                order=previous.pool(t,i,p,"asked")
                entries.append(dict(task=t,phase=p,i=i,question=q,hours=chosen,available=len(order)))
                if t not in AIR or chosen==default(t,i):continue
                new=measure(t,i,chosen)
                selected=[previous.all_doc(k) for k in order if previous.all_doc(k)["source"]!=METER]
                if new:
                    assert valid(new,PLACES[t],view(t)["times"][i],view(t)["end"][i])
                    docs[new["uid"]]=new
                    selected.append(new)
                keys[tag]=[d["uid"] for d in sorted(selected,key=lambda d:(d["ts"],d["uid"]),reverse=True)]
    publish(UPDATE,dict(sha=seal(dict(docs=docs,orders=keys),MORE),parent=sha(CATALOG),code=sha(Path(__file__)),
            entries=entries,replaced=list(keys),utc=utc(),count=len(docs)))
    print(utc(),len(entries),len(docs),list(keys))


@lru_cache(maxsize=1)
def addition():
    m=read(UPDATE)
    assert m["parent"]==sha(CATALOG) and m["sha"]==sha(MORE) and m["code"]==sha(Path(__file__))
    return json.loads(gzip.decompress(MORE.read_bytes()))


def pool(t,i,phase,kind):
    tag=f"{t}:{phase}:{i}"
    if kind=="asked" and tag in addition()["orders"]:return addition()["orders"][tag]
    return previous.pool(t,i,phase,kind)


def all_doc(k):
    if k in addition()["docs"]:return addition()["docs"][k]
    return previous.all_doc(k)


def first_texts(action,split):
    assert action=="first_windows" and split=="dev"
    for _,d in sorted(addition()["docs"].items()):
        yield clean(d["headline"])
        yield semantic(d)


def verify_extra():
    key=validate()
    with patch.multiple(index_facts,texts=first_texts,INDEX=VECS):
        return key,index_facts.validate("first_windows")


if __name__=="__main__":complete()
