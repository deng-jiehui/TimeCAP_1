"""Obtain original CFTC Traders in Financial Futures annual futures-only files. No outcome access."""
from value_data import (OUT,CACHE,SEED,SEEDS,TASKS,Path,sha,digest,read,publish,table,utc,monotonic,
       np,lru_cache,ArgumentParser,DAY,Counter,defaultdict,save_npz)
from value_sources import SESSION,save,hashkey
from datetime import datetime,date,timedelta,timezone
from io import BytesIO,StringIO
import requests,csv,time,re,zipfile
from zipfile import ZipFile

REPO=CACHE/'release_library'
ROOM=OUT/'release_library'
HOME=ROOM/'futures'
BASE=REPO/'cftc'
LEDGER=HOME/'archives.json'
SITE='https://www.cftc.gov/files/dea/history/'
GUIDE='https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalCompressed/index.htm'
YEARS=(2019,2020,2021)
UTC=timezone.utc
MAX_BYTES=16*1024**2


def config():
    return dict(source=sha(Path(__file__)),site=SITE,years=list(YEARS),guide=GUIDE,
        seed=SEED,seeds=list(SEEDS),limit=MAX_BYTES)


def file(year):
    assert year in YEARS
    return BASE/('fut_fin_txt_'+str(year)+'.zip')


def decode(body):
    if len(body)>MAX_BYTES:raise ValueError('unexpected archive size')
    with ZipFile(BytesIO(body))as f:
        records=[k for k in f.infolist()if not k.is_dir()]
        assert len(records)==1
        item=records[0]
        assert item.file_size<=MAX_BYTES and item.filename.lower().endswith('.txt')
        v=f.read(item)
    q=v.decode('cp1252')
    lines=csv.reader(StringIO(q))
    heading=next(lines)
    assert 'Market_and_Exchange_Names'in heading and 'Open_Interest_All'in heading
    values=[line for line in lines if line]
    assert values and all(len(x)==len(heading)for x in values)
    return item.filename,hashkey(v),heading,values


def acquire(y,offline):
    path=file(y);url=SITE+path.name
    start=monotonic()
    if not path.exists():
        if offline:raise FileNotFoundError(path)
        for k in range(4):
            try:
                r=SESSION.get(url,timeout=(10,45),allow_redirects=False)
                r.raise_for_status()
                if r.status_code!=200:raise RuntimeError('unexpected response')
                body=r.content
                decode(body)
                save(path,body)
                break
            except (requests.RequestException,zipfile.BadZipFile)as error:
                if k==3:raise
                print(utc(),y,type(error).__name__,flush=True)
                time.sleep(2**k)
        time.sleep(1.)
    member,hash_,columns,rows=decode(path.read_bytes())
    spec=dict(url=url,file=sha(path),member=member,payload=hash_,columns=columns,records=len(rows))
    side=path.with_suffix('.json')
    if not side.exists():publish(side,dict(spec=spec,utc=utc(),seconds=monotonic()-start))
    assert read(side)['spec']==spec
    return sha(side)


def run(offline):
    start=monotonic()
    if LEDGER.exists():verify();return
    items={}
    for y in YEARS:
        items[str(y)]=acquire(y,offline)
        print(utc(),y,file(y).stat().st_size,flush=True)
    publish(LEDGER,dict(spec=config(),files=items,utc=utc(),seconds=monotonic()-start))


@lru_cache(1)
def verify():
    u=read(LEDGER)
    assert u['spec']==config()
    for y in YEARS:assert acquire(y,True)==u['files'][str(y)]


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--offline',action='store_true')
    run(p.parse_args().offline)
