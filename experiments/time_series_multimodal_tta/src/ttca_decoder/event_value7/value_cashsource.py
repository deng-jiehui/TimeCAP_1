"""Retrieve a named index tape and a 2019-only daily level reference. No provider prices in Git."""
from value_data import (OUT,CACHE,SEED,SEEDS,SPEC,TASKS,SETUP,np,Path,read,sha,digest,monotonic,
                      utc,publish,save_npz,table,ArgumentParser,DAY,lru_cache,Counter,defaultdict,data)
from value_sources import save
from value_tickbook import timeline
from value_barview import open_ as us_open
from value_tapetime import LOCAL_ZONE
from datetime import datetime,timezone,timedelta
from urllib.parse import urlparse
from fcntl import flock,LOCK_EX,LOCK_NB
import hashlib,time,re,json,os,requests

from value_crossmarket import HOST,UNIT,call
import value_crossmarket,tempfile,io,csv
STORE=CACHE/'outside_quotes'/'index_levels'
AREA=OUT/'public_markets'/'index_levels'
DATASET='thillsss/SPX-MES-VIX-data'
REVISION='7a6df54b09f48496f5c3905927a12d255131bf42'
ITEM='SPX_full_1min_CT.txt'
FILE=STORE/ITEM
SCALE=STORE/'fred2019.csv'
SIGNED=AREA/'tape.json'
VENDOR=HOST+'/datasets/'+DATASET+'/resolve/'+REVISION+'/'+ITEM
TREE=HOST+'/api/datasets/'+DATASET+'/tree/'+REVISION
DAILY='https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500&cosd=2019-01-01&coed=2019-12-31'
CAPACITY=97264311
TARGET='64902b167f74dec4e848af91cf573aebe48c48f80edede289d181d1692ea4eb2'


def reference(raw):
    r=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    assert r.fieldnames==['observation_date','SP500']
    result={}
    for x in r:
        date=x['observation_date']
        assert re.fullmatch('2019-[0-9]{2}-[0-9]{2}',date)
        if x['SP500'] in ('','.'):continue
        assert date not in result
        v=float(x['SP500']);assert np.isfinite(v)and v>0
        result[date]=v
    assert len(result)>230
    return result


def catalog(session):
    with session.get(TREE,timeout=(10,30))as response:
        response.raise_for_status()
        row=next(v for v in response.json()if v['path']==ITEM)
        assert row['size']==CAPACITY and row['lfs']['oid']==TARGET
    return True


def part(session,lo,hi):
    headers={'Range':'bytes=%d-%d'%(lo,hi-1),'Accept-Encoding':'identity'}
    with session.get(VENDOR,allow_redirects=False,stream=True,timeout=(10,30))as link:
        if link.status_code!=302:raise RuntimeError('location '+str(link.status_code))
        destination=link.headers['Location']
        url=urlparse(destination)
        assert url.scheme=='https'and url.hostname.endswith(('.hf.co','.huggingface.co'))
        assert int(link.headers.get('X-Linked-Size',CAPACITY))==CAPACITY
    with requests.Session()as client:
        client.trust_env=False
        return segment(client,destination,headers,lo,hi)


def segment(client,location,headers,lo,hi):
    with client.get(location,headers=headers,stream=True,timeout=(15,70),allow_redirects=False)as r:
        if r.status_code!=206:raise RuntimeError('object '+str(r.status_code))
        url=urlparse(r.url)
        assert url.scheme=='https'and (url.hostname=='huggingface.co'or url.hostname.endswith(('.hf.co','.huggingface.co')))
        if r.headers.get('Content-Range')!='bytes %d-%d/%d'%(lo,hi-1,CAPACITY):
            raise RuntimeError('wrong object range')
        data_=r.content
        if len(data_)!=hi-lo:raise RuntimeError('short part')
        return data_


def request(session):
    with session.get(DAILY,timeout=(10,30))as r:
        r.raise_for_status()
        raw=r.content
        reference(raw)
        return raw


def validate():
    assert sha(FILE)==TARGET and FILE.stat().st_size==CAPACITY
    days=reference(SCALE.read_bytes())
    return dict(file=ITEM,revision=REVISION,source=DATASET,size=CAPACITY,sha=TARGET,daily=DAILY,
           day_count=len(days),daily_hash=sha(SCALE),seed=SEED,seeds=list(SEEDS),program=sha(Path(__file__)))


def acquire(session,offline):
    tick=monotonic()
    if SIGNED.exists():assert read(SIGNED)['spec']==validate();return
    if not SCALE.exists():
        assert not offline
        save(SCALE,call(lambda:request(session),'daily'))
    if not FILE.exists():
        assert not offline
        call(lambda:catalog(session),'directory')
        parts=[]
        for lo in range(0,CAPACITY,UNIT):
            hi=min(lo+UNIT,CAPACITY)
            f=STORE/('part-'+str(lo))
            if not f.exists():save(f,call(lambda:part(session,lo,hi),'index'))
            assert f.stat().st_size==hi-lo;parts.append(f)
            print(utc(),hi,CAPACITY,round(monotonic()-tick,1),flush=True)
        with tempfile.NamedTemporaryFile(dir=STORE,delete=False)as tmp:
            for piece in parts:tmp.write(piece.read_bytes())
        try:
            assert sha(Path(tmp.name))==TARGET
            os.link(tmp.name,FILE)
        finally:os.unlink(tmp.name)
        assert sha(FILE)==TARGET
        for p in parts:p.unlink()
    publish(SIGNED,dict(spec=validate(),seconds=monotonic()-tick,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true')
    STORE.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (STORE/'cash.lock').open('a')as lock,requests.Session()as s:
        flock(lock,LOCK_EX|LOCK_NB)
        acquire(s,p.parse_args().offline)
