"""Use the same Qwen3 embedding model and immutable inputs for the news policy and automated comparisons."""
from news_writer import *
from change_vectors import VECTORS as PREVIOUS
from embed import code,formatted,auto,state_query,vector_table,semantic,vec
import embed,shutil

INDEX=RUN/"vectors"
VECTORS=INDEX/"vectors.sqlite"
PIN=INDEX/"source.json"
SELECTED=RUN/"generated"


def text_of(row):
    return (row["topic"]+" "+row["q"]).strip() if row["status"]=="search" else ""


def adapt_rows(s):
    book=read(SELECTED/s/"complete.json")
    assert book["stage"]==s
    rows=[]
    for key,h in book["outputs"].items():
        p=SELECTED/s/(key+".json")
        assert sha(p)==h
        rows.append(fetch_rows(p,s,key,read(p)["spec"]["weights"]))
    return rows


def batch(s):
    return [cold(s,k)for k in (COLD if s in EPOCHS else COLD[:1])]+([]if s=="first" else adapt_rows(s))


def chunks(k):
    d=article(k)
    if readable(d):
        return [(a,b,d["body"][a:b])for a,b in corpus()["ranges"][k]]
    return [(0,len(d["display"]),d["display"])]


def inputs(tag,stage):
    assert stage=="dev"
    if tag=="archive":
        for k,d in sorted(corpus()["docs"].items()):
            yield semantic(d)
            yield clean(d["headline"])
            for a,b,text in chunks(k):yield text
        for t in TASKS:yield state_query(t)
        for s in PERIODS:
            for t,j in queries(s):yield formatted(auto(t,data(t,s),j))
        return
    assert tag in PERIODS
    for rows in batch(tag):
        for entry in rows:
            q=text_of(entry)
            if q:yield formatted(q)


def attach(create=False):
    if create and not PIN.exists():
        INDEX.mkdir(exist_ok=True,parents=True)
        assert not Path(str(PREVIOUS)+"-wal").exists()
        if not VECTORS.exists():shutil.copyfile(PREVIOUS,VECTORS)
        assert sha(PREVIOUS)==sha(VECTORS)
        publish(PIN,dict(copy=sha(PREVIOUS),catalogue=sha(LIB),code=sha(Path(__file__)),base=sha(MARK)))
    assert read(PIN)==dict(copy=sha(PREVIOUS),catalogue=sha(LIB),code=sha(Path(__file__)),base=sha(MARK))
    if embed.DB!=VECTORS:
        embed.INDEX=INDEX
        embed.DB=VECTORS
        vector_table.cache_clear()


def manifest(tag):return INDEX/(tag+"_dev.json")


@lru_cache(maxsize=8)
def checked(tag):
    attach()
    note=read(manifest(tag))
    keys=list(dict.fromkeys(code(x)for x in inputs(tag,"dev")))
    assert note["spec"]["ids"]==digest(keys) and note["spec"]["model"]==EMB.name
    state=sha256()
    for k in keys:state.update(vector_table()[k].tobytes())
    assert state.hexdigest()==note["hash"]
    return sha(manifest(tag))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("tag",choices=("archive",*PERIODS))
    p.add_argument("--physical",type=int,choices=(0,1))
    opt=p.parse_args()
    if not manifest(opt.tag).exists():
        assert not SEAL.exists() and opt.physical is not None
        attach(True)
        with patch.object(embed,"items",inputs):
            # The shared embedder checks physical 0/1 -> logical 2/3, RTX 3090 UUID, and occupation.
            embed.ingest(opt.tag,"dev",opt.physical)
    print(checked(opt.tag))
