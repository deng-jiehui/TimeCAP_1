"""Append verified IEM observation editions to the public sources. No target labels or predictions."""
from value_data import (OUT,CACHE,SEEDS,TASKS,SETUP,PARTS,read,sha,publish,digest,Path,utc,monotonic,
                         ArgumentParser,Counter,data,positions)
from value_sources import save,SESSION,hashkey
from value_archive import locations
from email.utils import parsedate_to_datetime
from datetime import datetime,timezone
from io import BytesIO
from PIL import Image
from fcntl import flock,LOCK_EX,LOCK_NB
from time import sleep
import requests,os


ROOT=OUT/'archive/echo'
STORE=CACHE/'raw/n0r'
OLD=tuple(CACHE.parent/p/'n0r'for p in ('stream_v1','release_v1'))
SERVICE='https://iem.weather.im/archive/data/'
SOURCE='https://mesonet.agron.iastate.edu/docs/nexrad_mosaic/'
COORDS='https://gist.github.com/Sheela2930/bf427bc526f792dbb9381383b840f89d'
SITES={'New York City':(40.714272,-74.005966),'San Francisco':(37.774929,-122.419418),
         'Houston':(29.763281,-95.363274)}
REGIONS={'NWS/OKX':'New York City','NWS/MTR':'San Francisco','NWS/HGX':'Houston'}
CLOCKS=(30,150)
PERIOD=2.6


def clocks():
    return sorted({int(data(t)['times'][i]) for t in TASKS if set(locations(t))&set(REGIONS)
                  for part in PARTS for i in positions(t,part)})


def address(ts,suffix):
    return SERVICE+datetime.fromtimestamp(ts,timezone.utc).strftime('%Y/%m/%d/GIS/uscomp/n0r_%Y%m%d%H%M.')+suffix


def contents(ts,raw,suffix,modified):
    if suffix=='wld':
        assert tuple(map(float,raw.split()))==(.01,0.,0.,-.01,-126.,50.)
    else:
        assert suffix=='png' and raw.startswith(b'\x89PNG')
        with Image.open(BytesIO(raw))as im:
            assert im.mode=='P' and im.size==(6000,2600)
            im.verify()
        if not modified or not ts-1800<=modified<=ts+1200:return 'unverified_time'
    return 'ok'


def existing(ts,suffix):
    filename=str(ts)+'.'+suffix
    for folder in (*OLD,STORE):
        path=folder/filename
        note=folder/(filename+'.json')
        if not note.exists():continue
        rec=read(note)
        assert rec['ts']==ts and rec['url']==address(ts,suffix) and rec['sha256']==sha(path)
        if rec['status']=='ok':assert contents(ts,path.read_bytes(),suffix,rec['modified'])=='ok'
        return path,rec
    return None,None


def fetch(ts,suffix):
    path,record=existing(ts,suffix)
    if path is not None:return path,record,True
    url=address(ts,suffix)
    for retry in (0,6,18):
        if retry:sleep(retry)
        start=monotonic()
        try:
            res=SESSION.get(url,timeout=(7,28),allow_redirects=False)
            if res.status_code in (403,429):raise RuntimeError('archive limit, stop: '+str(res.status_code))
            if res.status_code==404:return None,dict(url=url,ts=ts,status='missing'),False
            if res.status_code!=200:raise requests.RequestException('HTTP '+str(res.status_code))
            body=res.content
            last=res.headers.get('Last-Modified')
            modified=int(parsedate_to_datetime(last).timestamp()) if last and suffix=='png'else None
            status=contents(ts,body,suffix,modified)
            path=STORE/(str(ts)+'.'+suffix)
            save(path,body)
            row=dict(url=url,ts=ts,modified=modified,status=status,sha256=hashkey(body),utc=utc())
            save(STORE/(path.name+'.json'),row)
            return path,row,False
        except requests.RequestException as err:
            if retry==18:raise
            print(utc(),'retry',ts,type(err).__name__,flush=True)
        finally:sleep(max(0.,PERIOD-(monotonic()-start)))


def report(gap):return ROOT/('minutes_'+str(gap)+'.json')


def get(gap,offline):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    start=monotonic()
    times=clocks()
    assert len(times)>0
    payload=[(cut-gap*60,'png') for cut in times]
    checks=[(cut-gap*60,'wld') for cut in (times[0],times[len(times)//2],times[-1])]
    cfg=dict(software=sha(Path(__file__)),inputs=sha(SETUP),service=SERVICE,grid=SOURCE,
                locations=list(SITES),gap=gap,dates=digest(times),minimum_between=PERIOD)
    dest=report(gap)
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    STORE.mkdir(exist_ok=True,parents=True)
    with (STORE/'fetch.lock').open('a+')as f:
        flock(f,LOCK_EX|LOCK_NB)
        files={};log=Counter();prior=0
        for i,(ts,suffix)in enumerate([*checks,*payload]):
            if offline:
                path,rec=existing(ts,suffix)
                if not rec:continue
                reused=True
            else:path,rec,reused=fetch(ts,suffix)
            if suffix=='wld':assert rec['status']=='ok'
            else:
                log[rec['status']]+=1
                prior+=int(reused)
            files[str(ts)+'.'+suffix]=rec
            if i<4 or (i-2)%40==0 or i==len(payload)+2 or rec['status']!='ok':
                print(utc(),gap,sum(log.values()),'of',len(times),dict(log),'reused',prior,
                    'seconds',round(monotonic()-start,2),flush=True)
        if not offline:
            assert len(files)==len(checks)+len(payload)
            publish(dest,dict(spec=cfg,files=files,reused=prior,counts=dict(log),utc=utc(),seconds=monotonic()-start))
        print(utc(),gap,len(times),dict(log),'n to fetch',len(times)-prior)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--minutes',type=int,choices=CLOCKS,default=30)
    parser.add_argument('--offline',action='store_true')
    v=parser.parse_args()
    get(v.minutes,v.offline)
