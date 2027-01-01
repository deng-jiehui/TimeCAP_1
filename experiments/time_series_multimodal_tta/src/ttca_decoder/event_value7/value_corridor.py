"""Public METAR observing sites at the point of interest and on surrounding approaches. No outcome selection."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,CACHE,
      monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_mosaic import SITES,REGIONS,locations
from value_sources import SESSION,save,hashkey
from value_outreach import FILE,CASES,PLAN,plans_ as prompts
import value_outreach,value_mosaic
import re,json,csv,os,gzip,io,time,requests
from urllib.parse import urlencode,urlparse,urljoin
from datetime import datetime,timezone,timedelta
from collections import OrderedDict
from hashlib import sha256
from fcntl import flock,LOCK_EX,LOCK_NB
from contextlib import contextmanager
from zoneinfo import ZoneInfo
from math import radians,degrees,atan2,cos,sin,asin,hypot

AREA=PLAN/'network'
STATIONS=AREA/'sites.json'
LOCAL=CACHE/'district'
START="2012-10-01"
STOP="2015-11-05"
NETWORKS=('NY','PA','NJ','CT','MA','MD','CA','TX','LA')
BASE='https://iem.weather.im'
ADDRESS=BASE+'/geojson/network/'
SERVICE=BASE+'/cgi-bin/request/asos.py'
POINTS=('north','northeast','east','southeast','south','southwest','west','northwest')
BANDS=((0.,55.),(55.,160.),(160.,310.))
MAX_RADIUS=6371.
THROTTLE=2.
LOCK=LOCAL/'pull.lock'


@contextmanager
def exclusive():
    LOCAL.mkdir(parents=True,exist_ok=True,mode=0o700)
    with LOCK.open('a+')as f:
        flock(f,LOCK_EX|LOCK_NB)
        yield


def date_clock(text):
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp())


def window():
    times=np.concatenate([data(t)['times']for t in TASKS if set(locations(t))&set(REGIONS)])
    assert date_clock(START)<int(times.min())and date_clock(STOP)==int(times.max())


def fetch(url):
    assert url.startswith(BASE+'/')
    start=monotonic()
    try:
        r=SESSION.get(url,timeout=(10,100),allow_redirects=False)
        if r.status_code!=200:raise RuntimeError('Observation server HTTP '+str(r.status_code))
        return r.content
    finally:time.sleep(max(0.,THROTTLE-(monotonic()-start)))


def catalogue(state,offline):
    u=ADDRESS+state+'_ASOS.geojson'
    q=LOCAL/'catalogue'/(state+'.json')
    if not q.is_file():
        if offline:raise FileNotFoundError(q)
        data_=fetch(u)
        assert json.loads(data_)['type']=='FeatureCollection'
        save(q,data_)
    rows=read(q)['features']
    out={}
    for r in rows:
        prop=r['properties'];k=r['id']
        if not re.fullmatch('[A-Z0-9]{3}',k)or prop.get('country')!='US':continue
        since=prop.get('archive_begin')
        if not since or since>START:continue
        # Avoid choosing future survivors. Only discard a site that had closed before the study.
        until=prop.get('archive_end')
        if until and until<START:continue
        lon,lat=r['geometry']['coordinates'][:2]
        out[k]=dict(code=k,lat=float(lat),lon=float(lon),since=since,network=state,name=prop['sname'])
    return dict(source=u,path=q.name,sha=sha(q)),out


def geodesic(origin,point):
    p,b=map(radians,origin);q,d=map(radians,point)
    a=sin(.5*(q-p))**2+cos(p)*cos(q)*sin(.5*(d-b))**2
    arc=2.*MAX_RADIUS*asin(min(1.,a**.5))
    course=degrees(atan2(sin(d-b)*cos(q),cos(p)*sin(q)-sin(p)*cos(q)*cos(d-b)))%360.
    return arc,course


def network(rows,origin):
    # One central site; then the closest site per bearing in each of two annuli.
    chosen={}
    for item in rows.values():
        r,angle=geodesic(origin,(item['lat'],item['lon']))
        for j,(lo,hi)in enumerate(BANDS):
            if not lo<=r<hi:continue
            tag='center'if j==0 else POINTS[int((angle+22.5)//45)%len(POINTS)]
            key=(j,tag)
            name=(r,item['code'])
            if key not in chosen or name<chosen[key][0]:
                chosen[key]=name,item|dict(range_km=r,bearing=angle,direction=tag,ring=j)
    return [v[1]for k,v in sorted(chosen.items())]


def spec():
    return dict(program=sha(Path(__file__)),source=sha(SETUP),bounds=[START,STOP],regions=list(SITES),
         networks=list(NETWORKS),seed=SEED,seeds=list(SEEDS),entries=sha(FILE),feedback=sha(CASES),
         bands=[list(k)for k in BANDS],axes=list(POINTS),mapping=sha(Path(value_mosaic.__file__)))


def build(offline):
    tic=monotonic();window();cfg=spec()
    if STATIONS.exists():
        assert read(STATIONS)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    raw={};logs={}
    with exclusive():
        for region in NETWORKS:
            logs[region],sites=catalogue(region,offline)
            for code,q in sites.items():
                assert raw.setdefault(code,q)==q
            print(utc(),region,len(sites),round(monotonic()-tic,1))
    circles={}
    for name,centre in SITES.items():
        selected=network(raw,centre)
        assert selected and selected[0]['ring']==0
        circles[name]=selected
        print(name,len(selected),[v['code']for v in selected])
    publish(STATIONS,dict(spec=cfg,metadata=logs,regions=circles,utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def sites():
    b=read(STATIONS)
    assert b['spec']==spec()
    for region,item in b['metadata'].items():assert sha(LOCAL/'catalogue'/item['path'])==item['sha']
    return b['regions']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true')
    build(p.parse_args().offline)
