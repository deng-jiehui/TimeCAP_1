"""Cache public UTC bid/ask archives for replay of quote observations before the cutoff."""
from value_data import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC)
from value_wordwire import cuts
from datetime import datetime,timezone
from fcntl import flock,LOCK_EX,LOCK_NB
from zipfile import ZipFile,BadZipFile
import os,requests,time,re,calendar

SERVICE='https://ticks.ex2archive.com/ticks/'
PROVIDER='https://www.exness.com/tick-history/'
START='201904'
PROXIES=('JP225m','US500m','USOILm','HK50m','DE30m')
OTHER=('JP225','US500')
SYMBOLS=PROXIES+OTHER
LIMIT=60*1024*1024
EXPANDED=650*1024*1024
ATTEMPTS=4
PLACE=OUT/'broker_quotes'
CACHE_=CACHE/'broker_quotes'
UTC=timezone.utc
HEADER=b'"Exness","Symbol","Timestamp","Bid","Ask"'


def bounds(month):
    d=datetime.strptime(month,'%Y%m').replace(tzinfo=UTC)
    a=int(d.timestamp())
    return a,a+DAY*calendar.monthrange(d.year,d.month)[1]


@lru_cache(1)
def periods():
    start=bounds(START)[0];last=int(max(cuts()));v=[]
    while start<last:
        k=datetime.fromtimestamp(start,UTC).strftime('%Y%m')
        v.append(k);start=bounds(k)[1]
    return v


def file(symbol,month):
    return 'Exness_'+symbol+'_'+month[:4]+'_'+month[-2:]+'.zip'


def where(symbol,month):
    return SERVICE+'/'.join((symbol,month[:4],month[-2:],file(symbol,month)))


def address(symbol,month):return CACHE_/symbol/file(symbol,month)
def mark(symbol):return PLACE/symbol/'received.json'


def settings(symbol):
    return dict(code=sha(Path(__file__)),seed=SEED,months=periods(),symbol=symbol,provider=PROVIDER,
          source=SERVICE,training=sha(SETUP),end=int(max(cuts())),archive='retrospective replay only')


def inspect(f,symbol,month):
    if not 0<f.stat().st_size<LIMIT:raise ValueError('file size')
    name=file(symbol,month)[:-3]+'csv'
    with ZipFile(f)as z:
        x=z.infolist()
        if len(x)!=1 or x[0].filename!=name or not 0<x[0].file_size<EXPANDED:
            raise ValueError('unexpected format')
        with z.open(name)as h:
            if h.readline().strip()!=HEADER:raise ValueError('columns')
            first=h.readline().lower()
            if first and not first.startswith(('"exness","'+symbol.lower()+'",').encode()):
                raise ValueError('symbol')
    return sha(f)


def fetch(s,symbol,month,offline):
    f=address(symbol,month);log=f.with_suffix('.json');url=where(symbol,month)
    if log.exists():
        d=read(log);assert d['url']==url
        if d['status']=='stored':assert d['sha']==sha(f)
        return d
    if offline:raise FileNotFoundError(log)
    for i in range(ATTEMPTS):
        try:
            with s.get(url,timeout=(14,48),stream=True,allow_redirects=False)as response:
                if response.status_code in (404,410):
                    if i==0:raise ValueError('retry missing')
                    d=dict(url=url,status='missing',http=response.status_code)
                    break
                if response.status_code!=200:raise RuntimeError(str(response.status_code))
                p=f.with_suffix('.partial')
                with p.open('wb')as out:
                    for block in response.iter_content(262144):
                        out.write(block)
                        if out.tell()>=LIMIT:raise ValueError('oversize')
                if 'Content-Length'in response.headers and not response.headers.get('Content-Encoding'):
                    if int(response.headers['Content-Length'])!=p.stat().st_size:raise ValueError('short record')
                h=inspect(p,symbol,month)
                if not f.exists():p.rename(f)
                else:
                    assert sha(f)==h
                    p.unlink()
                d=dict(url=url,status='stored',sha=h,size=f.stat().st_size,modified=response.headers.get('Last-Modified',''))
            break
        except (requests.RequestException,OSError,BadZipFile,EOFError,ValueError,RuntimeError)as e:
            print(utc(),symbol,month,'retry',i,type(e).__name__,str(e)[:73],flush=True)
            if i+1==ATTEMPTS:raise
            time.sleep(2**i)
    publish(log,d)
    return d


def inventory(symbol):
    m=read(mark(symbol))
    assert m['cfg']==settings(symbol)and set(m['records'])==set(periods())
    return m


def run(symbol,offline):
    tic=monotonic();d=CACHE_/symbol
    d.mkdir(exist_ok=True,parents=True)
    with (CACHE_/'access.lock').open('a')as lock,requests.Session()as s:
        flock(lock,LOCK_EX|LOCK_NB);s.trust_env=False
        if not mark(symbol).exists():
            files={};n=0;size=0
            for month in periods():
                v=fetch(s,symbol,month,offline);files[month]=v
                n+=int(v['status']=='stored');size+=v.get('size',0)
                print(utc(),symbol,month,v['status'],n,size,round(monotonic()-tic,1),flush=True)
            publish(mark(symbol),dict(cfg=settings(symbol),records=files,stored=n,size=size,
                     seconds=monotonic()-tic,utc=utc()))
        a=inventory(symbol)
        for key,z in a['records'].items():
            if z['status']=='stored':assert sha(address(symbol,key))==z['sha']
        print(utc(),symbol,a['stored'],'months',a['size'],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('symbol',choices=SYMBOLS)
    p.add_argument('--offline',action='store_true')
    v=p.parse_args();run(v.symbol,v.offline)
