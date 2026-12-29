"""One label-free semantic index. Both learned and automatic retrieval use identical vectors."""
from stream_config import *
from build_bank import archive,NOTE
from stream_base import load
from act import target
from vector_full import model,embed,EMB,LIMIT
from inputs import clean
from events import query
from argparse import ArgumentParser
from functools import lru_cache
from collections import defaultdict
import sqlite3,hashlib,fcntl,json

INDEX=OUT/"vectors"
DB=INDEX/"vectors.sqlite"


def semantic(d):
    return clean(d["headline"]+" "+d["display"])


def auto(t,z,i):
    return clean(SPEC[t]["question"]+" "+str(z["summary"][i]))


def state_query(t):
    return query(SPEC[t]["question"])


def formatted(q):
    return query(clean(q))


def items(action,split):
    if action=="initial":
        for d in archive()[0].values():
            yield semantic(d)
            yield clean(d["headline"])
        for t in TASKS:
            yield state_query(t)
            z=load(t)
            for i in np.flatnonzero(z["times"]>0):
                yield formatted(auto(t,z,i))
        action="first"
    for t in TASKS:
        doc=read(target(action,split,t))
        for r in doc["rows"]:
            if r["status"]=="search":yield formatted(r["query"])


@lru_cache(maxsize=200000)
def code(s):
    return hashlib.sha256(s.encode()).hexdigest()


@lru_cache(maxsize=1)
def vector_table():
    lookup={}
    with sqlite3.connect("file:"+str(DB)+"?mode=ro",uri=True) as con:
        for k,v in con.execute("SELECT id,embedding FROM vectors ORDER BY id"):
            lookup[k]=np.frombuffer(v,dtype="<f4")
    return lookup


def vec(s):
    return vector_table()[code(s)]


def ingest(action,split,physical):
    assert split=="dev" or LOCK.exists() and not SCORE.exists()
    start=monotonic()
    name=INDEX/(action+"_"+split+".json")
    groups={code(x):x for x in items(action,split)}
    spec=dict(code=sha(Path(__file__)),index=sha(NOTE),ids=digest(list(groups)),
            model=EMB.name,seed=SEED,LIMIT=LIMIT,weight=read(SOURCE/"public/vectors.json")["weight"])
    INDEX.mkdir(exist_ok=True,parents=True)
    with (INDEX/"writing.lock").open("a+") as lock,sqlite3.connect(DB) as con:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        con.execute("CREATE TABLE IF NOT EXISTS vectors(id TEXT PRIMARY KEY, embedding BLOB NOT NULL)")
        present={x[0] for x in con.execute("SELECT id FROM vectors")}
        missing=[k for k in groups if k not in present]
        if name.exists():
            assert not missing and read(name)["spec"]==spec
        card=None
        print(utc(),"unique",len(groups),"missing",len(missing),flush=True)
        for pos in range(0,len(missing),384):
            ids=missing[pos:pos+384]
            if card is None:tok,net,card=model(physical)
            # ustc physical RTX 3090 0/1 -> CUDA 2/3. model() verifies name, load, UUID and visibility.
            values=embed(tok,net,[groups[k] for k in ids])
            np.testing.assert_allclose(np.linalg.norm(values,axis=1),1.,atol=.001)
            con.executemany("INSERT INTO vectors VALUES (?,?)",
                   [(k,a.astype("<f4").tobytes()) for k,a in zip(ids,values,strict=True)])
            con.commit()
            print(utc(),"indexed",pos+len(ids),"/",len(missing),flush=True)
    vector_table.cache_clear()
    signature=hashlib.sha256()
    for k in groups:signature.update(vector_table()[k].tobytes())
    if name.exists():
        assert read(name)["hash"]==signature.hexdigest()
    else:
        publish(name,dict(spec=spec,new=len(missing),total=len(groups),hash=signature.hexdigest(),
                          device=card,seconds=monotonic()-start,utc=utc()))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("action")
    p.add_argument("split",choices=("dev","review"))
    p.add_argument("--physical",type=int,choices=(0,1),required=True)
    a=p.parse_args()
    ingest(a.action,a.split,a.physical)
