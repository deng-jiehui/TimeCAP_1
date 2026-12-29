"""Append new in-period material to a private copy of the frozen vectors."""
from window_bank import *
import index_facts,embed,shutil
from embed import semantic,clean,vector_table

VECS=RESULTS/"vectors"
DB=VECS/"vectors.sqlite"
ORIGINAL=VECS/"source.json"
STAMP=VECS/"windows_dev.json"


def use():
    parent=index_facts.DB
    if not ORIGINAL.exists():
        assert not LOCKED.exists() and not STAMP.exists()
        VECS.mkdir(exist_ok=True,parents=True)
        assert not Path(str(parent)+"-wal").exists()
        if not DB.exists():shutil.copyfile(parent,DB)
        assert sha(DB)==sha(parent)
        publish(ORIGINAL,dict(parent=sha(parent),catalog=sha(CATALOG),utc=utc()))
    assert read(ORIGINAL)["parent"]==sha(parent) and read(ORIGINAL)["catalog"]==sha(CATALOG)
    if embed.DB!=DB:
        embed.DB=DB
        embed.INDEX=VECS
        vector_table.cache_clear()


def texts(action,split):
    assert action=="windows" and split=="dev"
    for key,d in sorted(extra()["store"].items()):
        yield clean(d["headline"])
        yield semantic(d)
        for a,b in extra()["intervals"].get(key,[]):yield d["body"][a:b]


@lru_cache(maxsize=1)
def full_intervals():
    return {**index_facts.intervals(),**extra()["intervals"]}


def validate():
    use()
    with patch.multiple(index_facts,texts=texts,INDEX=VECS):
        return index_facts.validate("windows")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--physical",type=int,choices=(0,1),required=True)
    args=p.parse_args()
    assert CATALOG.is_file() and not LOCKED.exists() and not COMPLETE.exists()
    use()
    from first_request import UPDATE,first_texts,verify_extra
    if UPDATE.exists() and STAMP.exists():
        with patch.object(embed,"items",first_texts):
            embed.ingest("first_windows","dev",args.physical)
        print(verify_extra())
        raise SystemExit()
    with patch.object(embed,"items",texts):
        # ustc physical 0/1 => logical 2/3. Existing model() checks visible type, usage and UUID.
        embed.ingest("windows","dev",args.physical)
    print("verified",validate())
