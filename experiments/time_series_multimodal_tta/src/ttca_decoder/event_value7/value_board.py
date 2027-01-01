"""Collect public Federal Reserve release and speech editions. Cache every date independently."""
from value_sources import (RAW,ROOT,save,hashkey,SESSION,clean,read,stamp,timezone,datetime,
               timedelta,BeautifulSoup,time,re,requests,json,gzip)
from fcntl import flock,LOCK_NB,LOCK_EX
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo
from datetime import date

HOST='https://www.federalreserve.gov'
PATHS=('press','speeches')
DOMAIN={k:HOST+'/json/ne-'+k+'.json'for k in PATHS}
LINK=re.compile(r'/newsevents/(?:pressreleases|speech)/([A-Za-z0-9_-]+)\.htm')
DIRECTORY=RAW/'board'
SOURCE=ROOT.parent/'windows_v1/reports'
START=date(2019,1,1)
STOP=date(2022,1,7)
NY=ZoneInfo('America/New_York')
INTERVAL=2.1
SEED=2026
ARCHIVED=DIRECTORY/'done.json'


def instant(text):
    dt=datetime.strptime(text,'%m/%d/%Y %I:%M:%S %p')
    return dt.replace(tzinfo=NY)


def valid(raw,name):
    if name in PATHS:
        row=json.loads(raw)
        return len(row)>1000 and all('d'in item or 'updateDate'in item for item in row)
    return (b'<html'in raw.lower()and (b'id="article"'in raw or b'<title>'in raw.lower()))


def existing(name,url):
    for older in (SOURCE,RAW):
        if older==SOURCE:p=older/(name+'.gz');q=p.with_suffix('.json')
        else:
            if not name.startswith('monetary')or not name.endswith('a'):continue
            p=older/('fomc_'+name[8:-1]+'.htm');q=Path(str(p)+'.json')
        if not (q.is_file()and p.is_file()):continue
        meta=read(q)
        if meta.get('url')!=url:continue
        raw=gzip.decompress(p.read_bytes())if older==SOURCE else p.read_bytes()
        if hashkey(raw)==meta.get('sha256')and valid(raw,name):
            return raw,dict(status=200,reused=True,original=meta['sha256'])
    return None


def fetch(name,url,offline):
    path=DIRECTORY/(name+'.gz');note=path.with_suffix('.json')
    if note.is_file():
        m=read(note)
        assert m['name']==name and m['url']==url
        if m['status']!=200:return m,None
        b=gzip.decompress(path.read_bytes())
        assert hashkey(b)==m['sha256']and valid(b,name)
        return m,b
    before=time.monotonic()
    cache=existing(name,url)
    if cache is not None:raw,extra=cache
    else:
        if offline:raise FileNotFoundError(path)
        for gap in (0,7,25):
            if gap:time.sleep(gap)
            issued=time.monotonic()
            try:
                r=SESSION.get(url,allow_redirects=False,timeout=(15,48))
                if r.status_code in (403,429):raise RuntimeError(f'service limit {r.status_code} at {name}')
                if name not in PATHS and r.status_code in (301,302,307,308,404,410):
                    raw=None;extra=dict(status=r.status_code,reused=False)
                    break
                if r.status_code!=200 or not valid(r.content,name):
                    raise requests.RequestException('invalid public response')
                assert r.url==url
                raw=r.content
                extra=dict(status=200,reused=False,last_modified=r.headers.get('Last-Modified',''))
                break
            except requests.RequestException as e:
                if gap==25:raise RuntimeError(type(e).__name__+' at '+name)from None
            finally:time.sleep(max(0.,INTERVAL-(time.monotonic()-issued)))
    if raw is not None:
        if path.is_file():assert gzip.decompress(path.read_bytes())==raw
        else:save(path,gzip.compress(raw,compresslevel=3,mtime=0))
    meta=dict(name=name,url=url,sha256=hashkey(raw)if raw else None,utc=stamp(),
          seed=SEED,seconds=time.monotonic()-before,**extra)
    save(note,meta)
    return meta,raw


def sources(offline):
    files={};counts=Counter();seen={}
    for key in PATHS:
        d,raw=fetch(key,DOMAIN[key],offline)
        assert d['status']==200
        files[key]=d['sha256']
        for r in json.loads(raw):
            if 'd'not in r:continue
            if len(r['d'].split())<2:
                if any(str(y) in r['d'] for y in range(START.year,STOP.year+1)):counts[key+'_undated']+=1
                continue
            dt=instant(r['d'])
            if not START<=dt.date()<STOP:continue
            path=r.get('l','');m=LINK.fullmatch(path)
            if not m:
                counts[key+'_not_html']+=1
                continue
            name=m[1]
            d=dict(kind=key,publication=r['d'],name=name,title=clean(r['t']),url=HOST+path,
                   author=clean(r.get('s','')),topic=clean(r.get('pt','')))
            if name in seen:
                counts[key+'_duplicate']+=1
                if instant(seen[name]['publication'])>=dt:continue
            seen[name]=d
    rows=sorted(seen.values(),key=lambda v:(instant(v['publication']),v['name']))
    return rows,files,dict(counts)


def gather(offline,stop=None):
    tic=time.monotonic()
    DIRECTORY.mkdir(exist_ok=True,parents=True)
    with (DIRECTORY/'fetch.lock').open('a+')as f:
        flock(f,LOCK_EX|LOCK_NB)
        jobs,index,issues=sources(offline)
        print(stamp(),len(jobs),Counter(d['kind']for d in jobs),issues)
        book={};statuses=Counter()
        for j,m in enumerate(jobs):
            if stop is not None and j>=stop:return
            name=m['name']
            r,_=fetch(name,m['url'],offline)
            book[name]=r['sha256'];statuses[(m['kind'],r['status'])]+=1
            if j<2 or (j+1)%15==0 or j+1==len(jobs):
                print(stamp(),j+1,'of',len(jobs),name,dict(statuses),round(time.monotonic()-tic,2))
        cfg=dict(index=index,other=issues,hashes=book,code=hashkey(Path(__file__).read_bytes()),
               first=START.isoformat(),end=STOP.isoformat(),seed=SEED,cadence=INTERVAL)
        if ARCHIVED.exists():
            assert read(ARCHIVED)['spec']==cfg
            return
        save(ARCHIVED,dict(spec=cfg,utc=stamp(),seconds=time.monotonic()-tic))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true')
    p.add_argument('--limit',type=int)
    a=p.parse_args();gather(a.offline,a.limit)
