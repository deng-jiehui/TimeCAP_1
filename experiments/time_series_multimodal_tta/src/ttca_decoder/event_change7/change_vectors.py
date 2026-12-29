"""Keep a private append-only vector store for the new readings, arbitrary requested hours and questions."""
from experience_prompt import *
from window_vectors import DB as OLD,full_intervals
from embed import semantic,clean,formatted,auto,vector_table
import embed,index_facts,shutil

LOCAL_VEC=DEST/"vectors"
VECTORS=LOCAL_VEC/"vectors.sqlite"
COPY=LOCAL_VEC/"parent.json"
INDEXED=LOCAL_VEC/"changes_dev.json"


@lru_cache(maxsize=None)
def keys_for(t,i,period):
    available=choices(t,i)
    if default(t,i)==period:return tuple(available)
    common=[k for k in available if finding(k)["source"]!=METER]
    extra_record=generated(t,i,period)
    if extra_record is not None:common.append(extra_record["uid"])
    return tuple(common)


@lru_cache(maxsize=None)
def generated(t,i,period):
    if default(t,i)!=period:return measure(t,i,period)


def request(t,i,v):
    row=questions(t,v)[i]
    return row["q"] if row["status"]=="search" else ""


@lru_cache(maxsize=1)
def expanded_records():
    docs=dict(catalogue()["docs"])
    for t in TASKS:
        for i in index(t,"forward"):
            for v in AGENTS:
                q=request(t,i,v)
                n=hours(q,default(t,i))
                addition=generated(t,i,n)
                if addition:
                    key=addition["uid"]
                    if key in docs:assert docs[key]==addition
                    docs[key]=addition
    return docs


def one(key):
    supplemental=expanded_records()
    if key in supplemental:return supplemental[key]
    return finding(key)


@lru_cache(maxsize=1)
def intervals():
    return {**full_intervals(),**catalogue()["intervals"]}


def texts(tag,phase):
    assert (tag,phase)==("changes","dev")
    for uid,d in sorted(expanded_records().items()):
        yield clean(d["headline"])
        yield semantic(d)
        for a,b in intervals().get(uid,[]):yield d["body"][a:b]
    for t in TASKS:
        for i in index(t,"forward"):
            for v in AGENTS:
                q=request(t,i,v)
                if q:yield formatted(q)


def use():
    if not COPY.exists():
        assert not PACKAGE.exists() and not INDEXED.exists()
        validate()
        reviewed()
        check_access()
        LOCAL_VEC.mkdir(exist_ok=True,parents=True)
        assert not Path(str(OLD)+"-wal").exists()
        if not VECTORS.exists():shutil.copyfile(OLD,VECTORS)
        assert sha(VECTORS)==sha(OLD)
        publish(COPY,dict(base=sha(OLD),requests=sha(CALLS),revision=sha(FINISH),access=sha(ACCESS),inventory=sha(INDEX_NOTE),utc=utc(),
              extra=digest(expanded_records()),program=sha(Path(__file__))))
    v=read(COPY)
    assert v["base"]==sha(OLD) and v["requests"]==sha(CALLS) and v["inventory"]==sha(INDEX_NOTE)
    assert v["program"]==sha(Path(__file__)) and v["extra"]==digest(expanded_records()) and v["revision"]==sha(FINISH)
    assert v["access"]==sha(ACCESS)
    if embed.DB!=VECTORS:
        embed.DB=VECTORS
        embed.INDEX=LOCAL_VEC
        vector_table.cache_clear()


def verified():
    use()
    with patch.multiple(index_facts,INDEX=LOCAL_VEC,texts=texts):return index_facts.validate("changes")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--physical",type=int,required=True,choices=(0,1))
    args=cli.parse_args()
    assert not PACKAGE.exists() and not PREDICTION.exists()
    use()
    with patch.object(embed,"items",texts):
        # Physical RTX 3090 0/1 map to logical 2/3. The embedding loader validates physical UUID and name.
        embed.ingest("changes","dev",args.physical)
    print(verified())
