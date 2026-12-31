"""Collect additional public cross-market observations, separate from the fixed index feeds."""
from value_sources import RAW,SESSION,save,read,hashkey,stamp
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from argparse import ArgumentParser
from zipfile import ZipFile
from time import monotonic,sleep
from urllib.parse import urlsplit
from fcntl import flock,LOCK_EX,LOCK_NB
import requests,os

ROOT=RAW/'quote'
BASE='https://www.histdata.com'
DOC=BASE+'/f-a-q/'
CLOCK='EST fixed UTC-05:00, minute start'
MARKETS={'NSXUSD':'Nasdaq 100','GRXEUR':'DAX','UDXUSD':'US dollar index','XAUUSD':'gold',
         'WTIUSD':'West Texas Intermediate crude','AUDJPY':'Australian dollar in yen'}
YEARS=(2019,2020,2021,2022)
DELAY=3.


class Form(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active=False
        self.fields={}

    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        if tag=='form'and d.get('id')=='file_down':
            assert d['method'].lower()=='post'and d['action']=='/get.php'
            self.active=True
        if self.active and tag=='input'and d.get('type')=='hidden':
            self.fields[d['name']]=d.get('value','')

    def handle_endtag(self,tag):
        if tag=='form':self.active=False


def link(code,year):
    assert code in MARKETS and year in YEARS
    return BASE+'/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/'+code+'/'+str(year)


def target(code,year):return ROOT/f'{code}_{year}.zip'


def check(code,year):
    p=target(code,year)
    meta=read(p.with_suffix('.json'))
    assert meta['url']==link(code,year) and meta['clock']==CLOCK
    if meta['status']=='ok':assert hashkey(p.read_bytes())==meta['sha256']
    return meta


def download(code,year,offline):
    begin=monotonic()
    url=link(code,year)
    p=target(code,year)
    note=p.with_suffix('.json')
    if note.exists():return check(code,year),'saved'
    assert not offline
    meta=dict(url=url,description=DOC,clock=CLOCK,instrument=MARKETS[code])
    for retry in (0,12,26):
        if retry:sleep(retry)
        try:
            res=SESSION.get(url,timeout=(10,45))
            assert urlsplit(res.url).netloc=='www.histdata.com'
            if res.status_code in (403,429):raise RuntimeError('provider unavailable '+str(res.status_code))
            res.raise_for_status()
            form=Form()
            form.feed(res.text)
            if not form.fields:
                return dict(meta,status='not_listed'),'skipped'
            assert 'tk'in form.fields and code in res.text and str(year)in res.text
            sleep(1.5)
            body=SESSION.post(BASE+'/get.php',data=form.fields,headers={'Referer':res.url},
                           timeout=(20,150),allow_redirects=False)
            if body.status_code in (403,429):raise RuntimeError('download unavailable '+str(body.status_code))
            body.raise_for_status()
            raw=body.content
            if not raw.startswith(b'PK'):return dict(meta,status='no_zip'),'skipped'
            with ZipFile(BytesIO(raw))as z:
                key,=[k for k in z.namelist()if k.upper().endswith('.CSV')and code in k and str(year)in k]
                assert z.getinfo(key).file_size<100_000_000
                n=z.read(key).count(b'\n')
                if n<50000:return dict(meta,status='incomplete'),'skipped'
            save(p,raw)
            save(note,dict(meta,key=key,status='ok',sha256=hashkey(raw),n=n,utc=stamp(),seconds=monotonic()-begin))
            return check(code,year),'received'
        except requests.RequestException as problem:
            if retry==26:raise RuntimeError(type(problem).__name__+' from public service') from None
        finally:sleep(DELAY)


def get(symbols,years,offline):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/'reception.lock').open('a+')as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        for s in symbols:
            for year in years:
                meta,kind=download(s,year,offline)
                print(stamp(),s,year,kind,meta['status'],meta.get('n',0),flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--symbols',nargs='+',choices=MARKETS,default=list(MARKETS))
    p.add_argument('--years',nargs='+',type=int,choices=YEARS,default=YEARS)
    p.add_argument('--offline',action='store_true')
    get(**vars(p.parse_args()))

