"""Copy the read-only vector cache and index only previously unseen text."""
from inventory import *
import embed,shutil
from embed import clean,semantic,formatted,code,vec,vector_table,auto
from release_vec import VDB
from unittest.mock import patch

INDEX=FACTS/"vectors"
DB=INDEX/"vectors.sqlite"
INIT=INDEX/"source.json"


def use():
    if not INIT.exists():
        assert not MANIFEST.exists()
        INDEX.mkdir(exist_ok=True,parents=True)
        assert not Path(str(VDB)+"-wal").exists()
        if not DB.exists():shutil.copyfile(VDB,DB)
        assert sha(DB)==sha(VDB)
        publish(INIT,dict(source=sha(VDB),utc=utc()))
    assert read(INIT)["source"]==sha(VDB)
    if embed.DB!=DB:
        embed.DB=DB
        embed.INDEX=INDEX
        vector_table.cache_clear()


@lru_cache(maxsize=1)
def intervals():return read(PLAIN)["intervals"]


def texts(tag,stage):
    assert stage=="dev"
    if tag=="catalogue":
        for key,d in sorted(bank()[1].items()):
            if d["source"] not in ADDED:continue
            yield clean(d["headline"])
            yield semantic(d)
            if readable(d):
                for i,j in intervals()[key]:yield d["body"][i:j]
        return
    if tag=="grounded":
        from ask_facts import plans
        for t in TASKS:
            for phase in STAGES:
                for row in plans(t,phase).values():
                    if row["status"]=="search":yield formatted(row["query"])
        return
    raise KeyError(tag)


def validate(tag):
    receipt=read(INDEX/(tag+"_dev.json"))
    expected=list(dict.fromkeys(code(s) for s in texts(tag,"dev")))
    assert len(expected)==receipt["total"] and digest(expected)==receipt["spec"]["ids"]
    import hashlib
    check=hashlib.sha256()
    for key in expected:check.update(vector_table()[key].tobytes())
    assert check.hexdigest()==receipt["hash"]
    return receipt["hash"]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("tag",choices=("catalogue","grounded"))
    p.add_argument("--physical",type=int,choices=(0,1),required=True)
    args=p.parse_args()
    assert MANUAL.is_file() and not MANIFEST.exists()
    use()
    with patch.object(embed,"items",texts):embed.ingest(args.tag,"dev",args.physical)
    print("verified",validate(args.tag),flush=True)
