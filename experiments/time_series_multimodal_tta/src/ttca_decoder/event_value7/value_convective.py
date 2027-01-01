"""Download historical categorical outlooks in chronological chunks. No prediction or label input."""
from value_sources import SESSION,save,hashkey,RAW,read,stamp
from datetime import date,datetime,timedelta,timezone
from argparse import ArgumentParser
from zipfile import ZipFile,BadZipFile
from io import BytesIO
from pathlib import Path
from time import monotonic,sleep
from fcntl import flock,LOCK_EX,LOCK_NB
import requests

REFERENCE='https://mesonet.agron.iastate.edu/request/gis/outlooks.phtml'
SERVICE='https://mesonet.agron.iastate.edu/cgi-bin/request/gis/outlooks.py'
STORE=RAW/'spc'
FIRST=date(2012,12,1)
CLOSE=date(2015,11,6)
WAIT=4.
SEED=2026


def pieces():
    a=FIRST
    while a<CLOSE:
        if a==FIRST:b=date(2013,1,1)
        elif a.month==10:b=date(a.year+1,1,1)
        else:b=date(a.year,a.month+3,1)
        b=min(b,CLOSE)
        yield a,b
        a=b


def params(a,b):
    kw=dict(type='C',d=[1,2],geom='geom_layers')
    for j,o in enumerate((a,b),1):
        kw.update({k+str(j):getattr(o,k,0)for k in ('year','month','day','hour','minute')})
    return kw


def url(a,b):return requests.Request('GET',SERVICE,params=params(a,b)).prepare().url


def file(a,b):return STORE/f'convective_{a}_{b}.zip'


def names(a,b):return 'outlooks_'+a.strftime('%Y%m%d0000_')+b.strftime('%Y%m%d0000.')


def verify(body,a,b):
    with ZipFile(BytesIO(body))as z:
        assert set(z.namelist())=={names(a,b)+k for k in ('prj','shp','shx','dbf')}
        assert len(z.namelist())==4 and sum(m.file_size for m in z.infolist())<300000000
        assert z.testzip()is None
        assert b'North_American_1983'in z.read(names(a,b)+'prj')
    return hashkey(body)


def acquire(a,b,offline):
    f=file(a,b);info=f.with_suffix('.json');target=url(a,b)
    if info.is_file():
        row=read(info)
        assert row['url']==target and row['sha256']==verify(f.read_bytes(),a,b)
        return 'cached'
    if offline:raise FileNotFoundError(str(info))
    for pause in [0,8,20]:
        if pause:sleep(pause)
        tick=monotonic()
        try:
            if f.is_file():body=f.read_bytes()
            else:
                resp=SESSION.get(target,timeout=(35,170),allow_redirects=False)
                resp.raise_for_status()
                if resp.status_code!=200 or resp.url!=target:raise ValueError('unexpected service')
                body=resp.content
            digest=verify(body,a,b)
            save(f,body)
            save(info,dict(url=target,sha256=digest,utc=stamp(),seconds=monotonic()-tick,
                reference=REFERENCE,seed=SEED))
            return 'new'
        except (requests.RequestException,BadZipFile)as e:
            if pause==20:raise RuntimeError(type(e).__name__+' at '+target)from None
        finally:sleep(max(0.,WAIT-(monotonic()-tick)))


def main(offline):
    STORE.mkdir(parents=True,exist_ok=True)
    with (STORE/'access.lock').open('a+')as f:
        flock(f,LOCK_EX|LOCK_NB)
        begin=monotonic()
        for a,b in pieces():
            status=acquire(a,b,offline)
            print(stamp(),a,b,status,file(a,b).stat().st_size,round(monotonic()-begin,2))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--offline',action='store_true')
    main(p.parse_args().offline)
