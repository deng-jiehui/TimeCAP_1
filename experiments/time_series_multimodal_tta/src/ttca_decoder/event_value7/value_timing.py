"""Compare two validity intervals of the very same document. The release clock itself never moves."""
from value_data import (OUT,CACHE,PARTS,TASKS,np,sha,Path,read,publish,table,utc,monotonic,digest,
                          positions,data,ArgumentParser,lru_cache,Counter)
from value_clocks import DOC
from value_offers import offers as original,mark as previously,brief
from value_books import catalogue,supplements,check,RECORD
from value_brief import brief as interval
from value_sources import save
import value_schemas as baseline
import value_topics as topics
from value_trials import freeze,review_calibration,mark as trial
from unittest.mock import patch
from contextlib import contextmanager
import gzip,json

ROOT=OUT/'catalogue/timing'


def mark(stage):
    return ROOT/stage/'complete.json'


def path(stage):
    return CACHE/'clock'/('same_issuer_'+stage+'.json.gz')


def inputs(stage):
    return dict(inventory=sha(RECORD),receipts=sha(previously(stage)),source=sha(Path(__file__)),clock=sha(DOC))


def convert(stage):
    tic=monotonic()
    dest=mark(stage)
    spec=inputs(stage)
    if dest.exists():
        assert read(dest)['spec']==spec and read(dest)['hash']==sha(path(stage))
        return
    assert not (OUT/'frozen.json').exists()
    db=catalogue()
    idx,docs=original(stage)
    parents=supplements()[0]
    additions={}
    changes={}
    stats=Counter()
    for uid,r in idx.items():
        s=db['views'][uid]
        assert r['time']==s['cut'] and s['cut']<=s['start']<s['end']
        if s['cut']==s['start']:continue
        new=dict(s,start=s['cut'],end=s['cut']+s['end']-s['start'])
        options={}
        seen={}
        for method,ref in r['options'].items():
            doc=docs[ref]
            assert doc['published']<new['cut']
            if not doc['when']:
                options[method]=ref
                continue
            if ref not in seen:
                old=db['docs'][doc['article']]
                check(s,old)
                parent=old['parent']
                obj=parents[parent] if parent in parents else db['docs'][parent]
                assert old['raw']==obj['content'] and obj['ts']==doc['published']
                assert json.loads(json.dumps(interval(s,obj)))==old
                choice=interval(new,obj)
                seen[ref]=None
                stats['checked']+=1
                if choice:
                    check(new,choice)
                    assert choice['parent']==parent
                    key=digest([choice['uid'],0])
                    v=brief(new,choice,0)
                    assert v['issuer']==doc['issuer']
                    assert additions.setdefault(key,v)==v
                    seen[ref]=key
                    stats['revised']+=int(v['body']!=doc['body'])
                else:stats['empty']+=1
            if seen[ref] is not None:options[method]=seen[ref]
        stats['clock']+=1
        changes[uid]=options
    pack=dict(archive=additions,lookup=changes)
    content=gzip.compress(json.dumps(pack,sort_keys=True).encode(),mtime=0)
    if path(stage).exists():assert path(stage).read_bytes()==content
    else:save(path(stage),content)
    publish(dest,dict(spec=spec,n=len(idx),counts=dict(stats),hash=sha(path(stage)),utc=utc(),seconds=monotonic()-tic))
    print(utc(),stage,dict(stats))


@lru_cache(3)
def aligned(stage):
    rec=read(mark(stage))
    assert rec['spec']==inputs(stage) and rec['hash']==sha(path(stage))
    records,docs=original(stage)
    pack=json.loads(gzip.decompress(path(stage).read_bytes()))
    records=dict(records)
    for k,v in pack['lookup'].items():records[k]=dict(records[k],options=v)
    return records,{**docs,**pack['archive']}

@contextmanager
def logical_clock():
    baseline.records.cache_clear()
    with patch.multiple(topics,offers=aligned),patch.multiple(baseline,offers=aligned,mark=mark,
              HERE=ROOT/'instruments'):
        yield
    baseline.records.cache_clear()


def evaluate(stage):
    with logical_clock():
        baseline.discover(stage)
        spec=dict(clock=inputs(stage),history=sha(baseline.receipt(stage)),panel=sha(mark(stage)))
        freeze('clock_instruments',stage,spec,baseline.decisions)
        if stage=='cal':review_calibration('clock_instruments')


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=PARTS)
    cli.add_argument('--evaluate',action='store_true')
    args=cli.parse_args()
    if args.evaluate:
        assert args.stage!='fit'
        evaluate(args.stage)
    else:convert(args.stage)
