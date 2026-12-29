"""Preserve the previous vector cache. Append to an isolated, checksum-validated copy."""
from frame import *
import embed,hashlib,shutil
from embed import vec,auto,semantic,formatted,clean,code,vector_table
from unittest.mock import patch

VECTORS=RUN/"vectors"
VDB=VECTORS/"vectors.sqlite"
ORIGINAL_DB=embed.DB
VNOTE=VECTORS/"initial.json"


def copy():
    assert not FROZEN.exists()
    VECTORS.mkdir(parents=True,exist_ok=True)
    if not VNOTE.exists():
        assert not Path(str(ORIGINAL_DB)+"-wal").exists()
        if not VDB.exists():shutil.copyfile(ORIGINAL_DB,VDB)
        assert sha(VDB)==sha(ORIGINAL_DB)
        publish(VNOTE,dict(hash=sha(ORIGINAL_DB),base=sha(SCREEN_RELEASE),utc=utc()))


def activate():
    assert read(VNOTE)["hash"]==sha(ORIGINAL_DB)
    if embed.DB!=VDB:
        embed.DB=VDB
        embed.INDEX=VECTORS
        vector_table.cache_clear()


def indexed(name):
    note=read(VECTORS/(name+"_dev.json"))
    assert note["spec"]["code"]==sha(Path(embed.__file__))
    return note


if __name__=="__main__":copy()
