"""Fetch immutable versions of public, third-party archives; never trust a redirect as a publication date."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_data import CACHE
from value_sources import SESSION,save,hashkey
from urllib.parse import urlsplit
from zipfile import ZipFile
from contextlib import contextmanager
from fcntl import flock,LOCK_EX,LOCK_NB
from datetime import datetime,timezone
import csv,json,re,os,time,io

AREA=OUT/'open_evidence'
LOCAL=CACHE/'published_v2'
REPO='https://www.kaggle.com/api/v1/datasets/download/'
HOME='https://www.kaggle.com/datasets/'
PART=4*1024**2
LIMIT=6
SOURCES={
 'transactions':('bankoleoluwole/spy-y19-y24-5m',2,'SPY.txt',4024710,14295531),
 'forums':('bayillageda/stocktwits-sentiment-data',1,'SPY_stocktwits_messages.csv',175864893,474505238)
}


def fetch(url,lo,end,total):
    with SESSION.get(url,allow_redirects=False,timeout=(10,25),stream=True)as r:
        if r.status_code not in (301,302,303,307,308):raise RuntimeError('catalog HTTP '+str(r.status_code))
        where=r.headers['Location']
    o=urlsplit(where)
    assert o.scheme=='https'and o.hostname=='storage.googleapis.com' and o.path.startswith('/kaggle-data-sets/')
    # Never write the signed download address to disk.
    with SESSION.get(where,headers={'Range':f'bytes={lo}-{end-1}'},allow_redirects=False,
            timeout=(15,70),stream=True)as a:
        if a.status_code!=206:raise RuntimeError('archive HTTP '+str(a.status_code))
        assert a.headers['Content-Range']==f'bytes {lo}-{end-1}/{total}'
        x=a.content
        assert len(x)==end-lo
        return x,a.headers['ETag']


def archive(key):return LOCAL/(key+'.zip')


def signature(key):
    f=archive(key);p=f.with_suffix('.json')
    m=read(p)
    assert m['spec']==list(SOURCES[key]) and m['sha']==sha(f)
    return m


def audit(file,key):
    _,_,name,size,actual=SOURCES[key]
    assert file.stat().st_size==size
    with ZipFile(file)as z:
        assert z.namelist()==[name]
        a=z.getinfo(name)
        assert a.file_size==actual
        assert z.testzip()is None
        with z.open(name)as stream:
            header=stream.readline(512).decode('utf-8-sig').rstrip()
            print(utc(),key,'columns',header[:195])
        return a.CRC


def obtain(key,offline):
    start=monotonic()
    name,v,entry,n,_=SOURCES[key];f=archive(key);p=f.with_suffix('.json')
    if p.exists():
        assert audit(f,key)==signature(key)['crc']
        return
    if offline:raise FileNotFoundError(key)
    base=REPO+name+'?datasetVersionNumber='+str(v)
    x=f.with_suffix('.partial');flag=f.with_suffix('.state')
    if not f.exists():
        pos=x.stat().st_size if x.exists()else 0
        assert pos<=n
        with x.open('ab')as fd:
            while pos<n:
                end=min(pos+PART,n)
                for attempt in range(LIMIT):
                    try:
                        raw,etag=fetch(base,pos,end,n)
                        break
                    except Exception as e:
                        print(utc(),key,pos,'retry',attempt+1,type(e).__name__)
                        if attempt+1==LIMIT:raise RuntimeError('Public download interrupted at '+str(pos))from None
                        time.sleep(2+attempt*3)
                save(flag,dict(url=base,etag=etag))
                fd.write(raw);fd.flush();os.fsync(fd.fileno())
                pos=end
                print(utc(),key,pos,n,round(monotonic()-start,2))
        audit(x,key);os.link(x,f);x.unlink()
    crc=audit(f,key)
    publish(p,dict(code=sha(Path(__file__)),spec=list(SOURCES[key]),page=HOME+name,
        public_url=base,etag=read(flag)['etag'],sha=sha(f),crc=crc,utc=utc(),seconds=monotonic()-start))


@contextmanager
def stream(key):
    signature(key)
    with ZipFile(archive(key))as z,z.open(SOURCES[key][2])as a:
        with io.TextIOWrapper(a,encoding='utf-8-sig',newline='')as src:yield src


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('keys',nargs='+',choices=tuple(SOURCES));p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    LOCAL.mkdir(parents=True,exist_ok=True)
    with (LOCAL/'transfer.lock').open('a')as guard:
        flock(guard,LOCK_EX|LOCK_NB)
        for q in a.keys:obtain(q,a.offline)
