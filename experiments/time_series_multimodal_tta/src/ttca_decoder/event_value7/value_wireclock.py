"""Bind text to the later CC capture with a purge margin. No present-day annotations are imported."""
from value_data import (OUT,CACHE,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,
    np,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from datetime import datetime,timezone
from hashlib import sha1,sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import csv,gzip,lzma,json,os,re,time,requests
from value_newsprint import (HOUSE,PRIVATE,BLOBS,LOG,obtain,authenticate,filename,setting)
from value_validity import (BASE,prior,PHASES,CLOSE,TRAIN,informative,state,STAMP)
import value_newsprint,value_validity
from unittest.mock import patch
from urllib.parse import urlsplit

UTC=timezone.utc
MINUTE=60
CUSHION=15*MINUTE
WINDOW=3*DAY
MIN_SIZE=280
OLDER={2017:('2933007e6c9e4583580e98625537b654a2360dc1',640040),
       2018:('af9ea168cc5652ba3e6aa69a15cb2c711d386a4d',700740)}
LIB=OLDER|BLOBS
ITEMS=HOUSE/'receipts.json'
FOLDER=PRIVATE/'editions.jsonl.gz'
ORIGIN='finance.yahoo.com'
PLAN=(BASE,*PHASES)


def spec():
    return dict(code=sha(Path(__file__)),source=sha(LOG),clock=sha(SETUP),population=sha(STAMP),
        seed=SEED,archives={str(k):list(v)for k,v in LIB.items()},minimum=MIN_SIZE,
        freshness=WINDOW,delay=CUSHION,history=sha(Path(value_validity.__file__)))


def get_time(v,aware=False):
    if not isinstance(v,str):return 0
    try:
        t=datetime.fromisoformat(v)
        if t.tzinfo is None:
            if aware:return 0
            t=t.replace(tzinfo=UTC)
        return int(t.timestamp())
    except (ValueError,OverflowError):return 0


def clean(text):return ' '.join(text.split()) if isinstance(text,str)else ''


def consume(d,counters,year,row,low,high):
    stamp=get_time(d.get('date_publish'));copy=get_time(d.get('date_download'),True)
    revised=get_time(d.get('date_modify'))
    url=clean(d.get('url'));domain=str(urlsplit(url).hostname)
    title=clean(d.get('title'));body=clean(d.get('maintext'))
    if not stamp or not copy or (d.get('date_modify')and not revised):failure='unknown_clock'
    elif stamp>copy or revised>copy:failure='inconsistent_clock'
    elif copy+CUSHION>=high or stamp<low-WINDOW:failure='outside'
    elif copy+CUSHION-stamp>=WINDOW:failure='already_stale'
    elif domain!=ORIGIN or d.get('source_domain')!=ORIGIN:failure='source'
    elif d.get('language')!='en':failure='language'
    elif not title or len(body)<MIN_SIZE:failure='missing_text'
    else:
        key=digest([year,row,url,stamp,copy,body])
        return dict(id=key,year=year,row=row,url=url,title=title,issuer=domain,text=body,
            stamp=stamp,revised=revised,capture=copy,available=copy+CUSHION,identity=digest(body.lower()))
    counters[failure]+=1


def scope(t,s):return prior(t)if s==BASE else state(t,s)


def samples():
    return {(t,s):scope(t,s)['times']for t in TASKS for s in PLAN}


def usable(d,cut):
    return d['available']<cut and cut-d['stamp']<=WINDOW


def choose(docs,cuts,exclusions):
    # Only the earliest visible capture of a body and canonical URL is retained. No later backfill.
    result=[];content=set();links=set()
    for v in sorted(docs,key=lambda x:(x['available'],x['id'])):
        i=cuts.searchsorted(v['available'],side='right')
        if i==len(cuts)or not usable(v,cuts[i]):
            exclusions['no_forecast_in_time']+=1
            continue
        url=v['url'].split('?')[0].split('#')[0].lower()
        if url in links or v['identity']in content:
            exclusions['repeat']+=1
            continue
        content.add(v['identity']);links.add(url);result.append(v)
    return result


def archive(offline):
    tic=monotonic()
    assert read(LOG)['spec']==setting()
    if ITEMS.exists():
        assert read(ITEMS)['spec']==spec()and read(ITEMS)['file']==sha(FOLDER)
        return
    cuts=np.unique(np.concatenate(list(samples().values())))
    sources={};total=0;docs=[];excluded=Counter()
    with (PRIVATE/'download.lock').open('a+')as lock,requests.Session()as s,patch.object(value_newsprint,'BLOBS',LIB):
        s.trust_env=False
        flock(lock,LOCK_EX|LOCK_NB)
        for year in sorted(LIB):
            sources[str(year)]=obtain(s,year,offline)
            with lzma.open(PRIVATE/filename(year),'rt',encoding='utf8')as f:content=json.load(f)
            for i,d in enumerate(content):
                v=consume(d,excluded,year,i,cuts[0],cuts[-1])
                if v:docs.append(v)
            total+=len(content)
            del content
            print(utc(),year,'raw',total,'clock and text',len(docs),round(monotonic()-tic,2),flush=True)
    cases=choose(docs,cuts,excluded)
    assert len(cases)+sum(excluded.values())==total
    rows=[]
    for (t,s),times in samples().items():
        windows=indexes(cases,times)
        sizes=np.array([len(v)for v in windows])
        r=dict(task=t,stage=s,n=len(sizes),nonempty=int(sum(sizes>0)),
            multiple=int(sum(sizes>=2)),readings=int(sum(sizes)),median=float(np.median(sizes)))
        rows.append(r)
        if s!=PHASES[-1] and r['nonempty']:print(r,flush=True)
    tmp=FOLDER.with_suffix('.part')
    with tmp.open('wb')as stream,gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0)as f:
        for x in cases:f.write((json.dumps(x,sort_keys=True,ensure_ascii=False)+'\n').encode())
    if FOLDER.exists():
        assert sha(tmp)==sha(FOLDER)
        tmp.unlink()
    else:tmp.rename(FOLDER)
    publish(ITEMS,dict(spec=spec(),table=table(ITEMS.with_suffix('.csv'),rows),file=sha(FOLDER),
        inputs=sources,documents=len(cases),count=total,exclude=dict(excluded),utc=utc(),seconds=monotonic()-tic))
    print(len(cases),excluded,round(monotonic()-tic,2))


@lru_cache(1)
def records():
    sig=read(ITEMS)
    assert sig['spec']==spec()and sig['file']==sha(FOLDER)
    with gzip.open(FOLDER,'rt',encoding='utf8')as f:docs=[json.loads(v)for v in f]
    assert len(docs)==sig['documents']
    return docs


def indexes(docs,times):
    stamps=np.array([d['stamp']for d in docs],int)
    at=np.array([d['available']for d in docs],int)
    assert (np.diff(at)>=0).all()
    lo=np.searchsorted(at,times-WINDOW,'left')
    hi=np.searchsorted(at,times,'left')
    windows=[]
    for a,b,c in zip(lo,hi,times,strict=True):
        pick=np.flatnonzero(stamps[a:b]>=c-WINDOW)+a
        assert np.all(at[pick]<c)
        windows.append(pick)
    return windows


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true')
    archive(p.parse_args().offline)
