"""Acquire issued routine and special reports. Only the original message may supply a value."""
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
from value_corridor import (AREA,STATIONS,LOCAL,START,STOP,SERVICE,POINTS,BASE,exclusive,fetch,
   geodesic,window,sites,date_clock)
from value_bulletin import GROUPS
import value_corridor,value_bulletin

REGISTRY=AREA/'reports.json'
RAW=LOCAL/'reports'
BATCH=4
KEYS=['station','valid','metar']
FORMS=(3,4)
AGENCY='https://mesonet.agron.iastate.edu/request/download.phtml?network=NY_ASOS'


def districts():
    b=sites()
    for office,name in REGIONS.items():
        items={v['code']:v for v in b[name]}
        for region,v in read(STATIONS)['metadata'].items():
            for row in read(LOCAL/'catalogue'/v['path'])['features']:
                code=row['id']
                if 'K'+code not in GROUPS[office] or code in items:continue
                lon,lat=row['geometry']['coordinates'][:2]
                prop=row['properties']
                assert prop['archive_begin']<=START
                r,a=geodesic(SITES[name],(lat,lon))
                assert r<100
                items[code]=dict(code=code,lat=lat,lon=lon,since=prop['archive_begin'],network=region,
                     name=prop['sname'],range_km=r,bearing=a,direction='center',ring=0)
        assert all(x[1:]in items for x in GROUPS[office])
        yield name,items


def bundles(regions):
    stations=sorted({k for rows in regions.values() for k in rows})
    for j in range(0,len(stations),BATCH):yield stations[j:j+BATCH]


def address(codes):
    d=dict(station=codes,data=KEYS[2:],tz='Etc/UTC',format='onlycomma',latlon='no',
           elev='no',missing='M',trace='T',report_type=list(FORMS))
    for j,text in enumerate((START,STOP),1):
        for what,num in zip(('year','month','day'),text.split('-'),strict=True):d[what+str(j)]=int(num)
    return SERVICE+'?'+urlencode(d,doseq=True)


def entries(body,codes):
    lines=csv.reader(io.StringIO(body.decode('ascii',errors='replace')))
    header=next(lines)
    assert header==KEYS,header
    for row in lines:
        if not row:continue
        assert len(row)>=3 and row[0]in codes and START<=row[1][:10]<STOP,row[:2]
        yield row[0],row[1],','.join(row[2:])


def acquire(codes,offline):
    tic=monotonic();url=address(codes)
    path=RAW/('_'.join(codes)+'.csv.gz');metadata=path.with_suffix('.json')
    if metadata.is_file():
        m=read(metadata)
        assert m['codes']==codes and m['url']==url and m['file']==sha(path)
        return m
    if path.exists():buf=gzip.decompress(path.read_bytes())
    else:
        if offline:raise FileNotFoundError(path)
        for step in (0,8,25):
            if step:time.sleep(step)
            try:buf=fetch(url);break
            except (requests.RequestException,RuntimeError)as exc:
                if step==25 or isinstance(exc,RuntimeError)and str(exc)[-3:]not in ('500','502','503','504'):raise
                print(utc(),type(exc).__name__,'retry',codes)
    counts=Counter();first={};last={}
    for k,at,_ in entries(buf,codes):
        counts[k]+=1
        first[k]=min(first.get(k,at),at)
        last[k]=max(last.get(k,at),at)
    if not counts:raise ValueError('Empty station bundle')
    if not path.exists():save(path,gzip.compress(buf,compresslevel=3,mtime=0))
    m=dict(codes=codes,url=url,path=path.name,file=sha(path),source=hashkey(buf),reports=dict(counts),
           first=first,last=last,utc=utc(),seconds=monotonic()-tic)
    save(metadata,m)
    return m


def config():
    return dict(program=sha(Path(__file__)),regions=sha(STATIONS),seed=SEED,
       catalogue=sha(Path(value_corridor.__file__)),reference=AGENCY,bounds=[START,STOP],forms=list(FORMS),
       keys=KEYS,pack=BATCH,hubs=sha(Path(value_bulletin.__file__)))


def run(offline,preview):
    tic=monotonic();window()
    areas=dict(districts());spec=config()
    if REGISTRY.is_file():
        assert read(REGISTRY)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    files=[];counts={}
    with exclusive():
        for codes in bundles(areas):
            item=acquire(codes,offline)
            print(utc(),codes,item['reports'],round(monotonic()-tic,1),flush=True)
            files.append(item)
            counts.update(item['reports'])
            if preview:return
    publish(REGISTRY,dict(spec=spec,files=files,districts=areas,total=sum(counts.values()),
        reports=counts,seconds=monotonic()-tic,utc=utc()))


def streams():
    reg=read(REGISTRY)
    assert reg['spec']==config()
    for m,codes in zip(reg['files'],bundles(reg['districts']),strict=True):
        q=RAW/m['path']
        assert m['codes']==codes and sha(q)==m['file']and m['url']==address(codes)
        buf=gzip.decompress(q.read_bytes())
        assert hashkey(buf)==m['source']
        yield codes,entries(buf,codes)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true');p.add_argument('--preview',action='store_true')
    z=p.parse_args();run(z.offline,z.preview)
