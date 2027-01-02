"""Run a disjoint set of prompts concurrently. No changes to a previous generation cache."""
from value_boundaryask import (OUT,Path,SEED,sha,read,digest,ArgumentParser,utc,monotonic,FIRST,TRAIN,
       CLOSE,request,write,settings,prompts,file,verify)
from contextlib import closing
from unittest.mock import patch
import value_seek,sqlite3,json

MAIN=value_seek.CACHE
SPACE=MAIN.parent/'parallel'
AUX=SPACE/'prompts.sqlite'
SCHEMA='CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, mode INTEGER, result TEXT, tokens INTEGER, generated INTEGER)'


def restore(path,sources,keys):
    path.parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(path))as dest:
        dest.execute(SCHEMA)
        known={k for k, in dest.execute('SELECT key FROM replies')}
        count=0
        for source in sources:
            if not source.exists():continue
            assert source.resolve()!=path.resolve()
            with closing(sqlite3.connect('file:'+str(source)+'?mode=ro',uri=True))as origin:
                for row in origin.execute('SELECT key,mode,result,tokens,generated FROM replies WHERE mode=0'):
                    if row[0]in keys and row[0]not in known:
                        dest.execute('INSERT INTO replies VALUES (?,?,?,?,?)',row)
                        known.add(row[0]);count+=1
        dest.commit()
        return count


def run(physical):
    assert physical in (0,1)
    a=prompts(TRAIN,FIRST);b=prompts(CLOSE,FIRST)
    original=set(request(a)[0]);pending=set(request(b)[0])
    assert not original.intersection(pending)
    target=file(CLOSE,FIRST);spec=settings(CLOSE,FIRST)
    if not target.exists():
        n=restore(AUX,[MAIN],pending)
        print(utc(),'disjoint',len(original),len(pending),'copied',n,flush=True)
        # The shared backend verifies that physical RTX 3090 0/1 map to logical 2/3 before loading.
        with patch.multiple(value_seek,ARCHIVE=SPACE,CACHE=AUX):write(target,spec,b,physical)
    verify(target,b,spec)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--physical',type=int,choices=(0,1),required=True)
    run(p.parse_args().physical)
