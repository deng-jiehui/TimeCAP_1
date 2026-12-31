"""Full-text, dated snapshots. The same availability checks and candidate set serve every policy."""
from replay_data import (Path, OUT, CACHE, PARTS, TASKS, SPEC, DAY, HOUR, SETUP, sha, utc, publish,
                         data, check, clean, digest, read, Counter, monotonic, json, os, hashlib, lru_cache)
import gzip
import re
from bisect import bisect_right
from argparse import ArgumentParser
# Reuse the original adapters for issuer locations. Scope is publication metadata, never a feature.
import news_setup
from raw_bodies import RAW, LOCAL
from source_scope import scope, allowed, locations
from collections import defaultdict

MANIFEST=OUT/'sources/archive.json'
BUNDLE=CACHE/'archive.json.gz'
WORD_LIMIT=1500
OVERLAP=210


def signature(s):
    return hashlib.sha256(s.encode('utf8')).hexdigest()


def split_body(text):
    """Split the entire article with overlap, never drop a tail or silently use a snippet."""
    lo=0
    assert text.strip()
    while lo<len(text):
        hi=min(len(text),lo+WORD_LIMIT)
        if hi<len(text):
            pos=max(text.rfind(x,lo+WORD_LIMIT*2//3,hi) for x in ('. ','! ','? ','\n'))
            if pos>=0:
                hi=pos+1
            else:
                space=text.rfind(' ',lo+WORD_LIMIT*2//3,hi)
                if space>=0:
                    hi=space
        yield lo,hi
        if hi==len(text):
            break
        lo=hi-OVERLAP


def sources():
    assert sha(RAW)==read(LOCAL)['sha256']
    with RAW.open() as f:
        for line in f:
            d=json.loads(line)
            # No warning is treated as active without a cancellation and replacement ledger.
            if d['stream']=='active':
                continue
            assert d['content']==signature(d['body'])
            yield d


def attributes(t,part,i):
    z=data(t,part)
    cut=int(z['times'][i])
    end=int(z['end'][i])
    if SPEC[t]['calendar']=='C1':
        start=end-DAY
    elif SPEC[t]['calendar']=='C3':
        start=end-7*DAY
    else:
        start=cut
    assert cut<=start<end
    return cut,start,end


def file_at(d):
    # Local short-lived bulletins have a twelve-hour publication window. All other news has 14 days.
    return 12*HOUR if scope(d) is not None else 14*DAY


def make():
    if MANIFEST.exists():
        assert sha(BUNDLE)==read(MANIFEST)['output']
        print(read(MANIFEST)['counts'])
        return
    started=monotonic()
    check()
    CACHE.mkdir(exist_ok=True,parents=True)
    views={}
    windows=defaultdict(list)
    for part in PARTS:
        for t in TASKS:
            z=data(t,part)
            for i,key in enumerate(z['ids']):
                cut,start,end=attributes(t,part,i)
                assert key not in views
                views[str(key)]=dict(part=part,task=t,i=i,cut=cut,start=start,end=end,items=[])
                windows[t].append((cut,str(key)))
    for t in windows:
        windows[t].sort()
    docs={}
    counts=Counter()
    for d in sources():
        ts=d['ts']
        for t,w in windows.items():
            if ts<w[0][0]-14*DAY or ts>w[-1][0]:
                continue
            if not allowed(locations(t),scope(d)):
                continue
            a=bisect_right(w,ts,key=lambda v:v[0])
            b=bisect_right(w,ts+file_at(d),key=lambda v:v[0])
            if a>=b:
                continue
            key=d['uid']
            if key in docs:
                assert docs[key]['content']==d['content'] and docs[key]['ts']==ts
            else:
                d['ranges']=list(split_body(d['body']))
                docs[key]=d
                counts[d['stream']]+=1
            for _,r in w[a:b]:
                views[r]['items'].append(key)
    active=set()
    for r in views.values():
        seen=set()
        ids=[]
        for u in sorted(r['items'],key=lambda u:(-docs[u]['ts'],u)):
            d=docs[u]
            assert 0<r['cut']-d['ts']<=file_at(d)
            key=d['content']
            if key in seen:
                continue
            seen.add(key)
            ids.append(u)
            active.add(u)
        r['items']=ids
    docs={k:v for k,v in docs.items() if k in active}
    coverage=[]
    for part in PARTS:
        for t in TASKS:
            rows=[r for r in views.values() if (r['task'],r['part'])==(t,part)]
            sizes=[len(r['items']) for r in rows]
            coverage.append(dict(task=t,part=part,n=len(rows),any=sum(i>0 for i in sizes),
              multiple=sum(i>1 for i in sizes),candidates=sum(sizes),maximum=max(sizes),
              earlier_cut=sum(r['cut']<r['start'] for r in rows)))
    info=dict(records=len(views),documents=len(docs),chunks=sum(len(d['ranges']) for d in docs.values()),
        kinds=dict(Counter(d['stream']for d in docs.values())))
    tmp=BUNDLE.with_suffix('.tmp'+str(os.getpid()))
    with tmp.open('xb') as file,gzip.GzipFile(fileobj=file,mode='wb',mtime=0,filename='',compresslevel=1) as f:
        f.write(json.dumps(dict(docs=docs,views=views),ensure_ascii=False,separators=(',',':')).encode())
    if BUNDLE.exists():
        assert sha(BUNDLE)==sha(tmp)
    else:
        os.link(tmp,BUNDLE)
    tmp.unlink()
    coverage_file=OUT/'sources/coverage.csv'
    h=news_setup.table(coverage_file,coverage)
    publish(MANIFEST,dict(code=sha(Path(__file__)),input=read(LOCAL)['sha256'],baseline=sha(SETUP),
           coverage=h,output=sha(BUNDLE),counts=info,seconds=monotonic()-started,utc=utc(),
           exposure='Strictly before the cutoff. All available press, signed statements and scoped bulletins.'))
    print(info)
    print(coverage_file.read_text())


@lru_cache(None)
def archive():
    spec=read(MANIFEST)
    assert spec['baseline']==sha(SETUP) and spec['code']==sha(Path(__file__)) and spec['output']==sha(BUNDLE)
    with gzip.open(BUNDLE,'rt') as f:
        return json.load(f)


if __name__=='__main__':
    ArgumentParser().parse_args()
    make()
