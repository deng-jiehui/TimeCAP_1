"""Extend the public guidance used for auxiliary experience, without touching benchmark labels."""
from value_data import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP)
from value_airhour import (STORE,DIRECTORY,CATALOG,CLOCK,PRODUCT,CYCLES,MONTHS,SECONDS,
    path,verify,os,gzip,sleep,flock,LOCK_NB,LOCK_EX,SESSION,save,hashkey,requests)
from value_specials import REGISTRY,streams,config as receipt_config
from value_bulletin import (GROUPS,BUFFER,ALL,snapshot,parse_num,block,H,datetime,timezone,timekey,re)
from value_weathercodes import state,WAIT,HEADER,WET,START,STOP,date_clock,REGIONS,locations
import value_airhour,value_specials,value_bulletin,value_weathercodes

ORIGIN=OUT/'confirmations'
LOCAL=CACHE/'confirmations'
MONTH0=('201210','201211')
CALENDAR=(*MONTH0,*MONTHS)
NEW=LOCAL/'extra'
SIGN=ORIGIN/'early.json'
STATUS='Original forecast cycle plus 90 min. Observations plus 30 min, and complete periods only.'
FORECAST='https://vlab.noaa.gov/web/mdl/lamp-archived-bulletins'
OBSERVATION='https://www.weather.gov/media/surface/WSOH8.pdf'


def edition(month,hour):
    assert month in CALENDAR and hour in CYCLES
    if month in MONTHS:return path(month,hour)
    return NEW/f'lmp_lavtxt.{month}.{hour:02d}z.gz'


def retrieve(m,h,offline):
    p=edition(m,h);stamp=p.with_suffix('.json')
    if stamp.exists():return verify(p)
    assert m in MONTH0
    url=DIRECTORY+p.name
    assert url.startswith('https://lamp.mdl.nws.noaa.gov/')
    if p.exists():buf=p.read_bytes()
    else:
        if offline:raise FileNotFoundError(p.name)
        for wait in (0,12,45):
            sleep(wait)
            tic=monotonic()
            try:
                r=SESSION.get(url,timeout=(15,90),allow_redirects=False)
                if r.status_code in (403,429):raise RuntimeError('unavailable '+str(r.status_code))
                r.raise_for_status();buf=r.content
                if not buf.startswith(b'\x1f\x8b')or len(buf)>50_000_000:raise ValueError(p.name)
                if b'GFS LAMP GUIDANCE' not in gzip.decompress(buf)[:65536]:raise ValueError('wrong payload')
                save(p,buf);break
            except (requests.RequestException,EOFError,gzip.BadGzipFile):
                if wait==45:raise
            finally:sleep(max(0.,SECONDS-(monotonic()-tic)))
    assert b'GFS LAMP GUIDANCE'in gzip.decompress(buf)[:65536]
    save(stamp,dict(url=url,sha256=hashkey(buf),cycle=h,month=m,bytes=len(buf),directory=CATALOG,utc=utc()))
    return verify(p)


def build(offline):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    tic=monotonic()
    spec=dict(source=sha(Path(__file__)),original=sha(Path(value_airhour.__file__)),training=sha(SETUP),
              seed=SEED,months=list(CALENDAR),cycles=list(CYCLES),document=FORECAST)
    if SIGN.exists():assert read(SIGN)['spec']==spec;return
    assert not (OUT/'frozen.json').exists()
    NEW.mkdir(exist_ok=True,parents=True)
    with (NEW/'lock').open('a+')as f:
        flock(f,LOCK_EX|LOCK_NB)
        sources={}
        for m in CALENDAR:
            for h in CYCLES:
                u=retrieve(m,h,offline)
                p=edition(m,h)
                sources[p.name]=sha(p.with_suffix('.json'))
                if m in MONTH0:print(utc(),p.name,u['bytes'],round(monotonic()-tic,2),flush=True)
        publish(SIGN,dict(spec=spec,sources=sources,seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true')
    build(p.parse_args().offline)
