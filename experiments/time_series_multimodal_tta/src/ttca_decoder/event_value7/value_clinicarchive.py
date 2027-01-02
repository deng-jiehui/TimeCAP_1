"""Capture the original CDC clinical-laboratory attachments by surveillance week, not a revised time series."""
from value_data import (SEED,SEEDS,SETUP,TASKS,np,OUT,CACHE,Path,read,sha,publish,table,utc,
      monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,data)
from value_sources import save,hashkey,requests,gzip,clean,BeautifulSoup
from value_validviews import clock
from datetime import date,datetime,timezone,timedelta
from email.utils import parsedate_to_datetime
from time import sleep

HERE=OUT/'archive'/'clinical_editions'
RAW=CACHE/'clinical_editions'/'raw'
NOTE=HERE/'closed.json'
EXAMPLE='https://www.cdc.gov/flu/weekly/weeklyarchives2016-2017/data/whoAllregt_cl26.html'
WEEKS='https://stacks.cdc.gov/view/cdc/22305/cdc_22305_DS1.pdf'
SIZE=2_000_000
ETC=timezone.utc
PREFIX=12
STEP=timedelta(days=7)


def period(d):
    # MMWR weeks run Sunday through Saturday. The year is that of the Wednesday.
    assert d.weekday()==5
    y=(d-timedelta(days=3)).year
    jan=date(y,1,4)
    start=jan-timedelta(days=(jan.weekday()+1)%7)
    w=(d-start).days//7+1
    assert 1<=w<=53
    return y,w


def link(day):
    y,w=period(day);season=y-int(w<40)
    return f'https://www.cdc.gov/flu/weekly/weeklyarchives{season}-{season+1}/data/whoAllregt_cl{w:02}.html'


@lru_cache(1)
def days():
    # This stream is for the two original weekly tasks. Only the target forecast calendar is read.
    from value_peerfeeds import REPORTS,sources
    z=[clock(t)['times']for t in TASKS if REPORTS in sources(t)]
    lo=min(int(x.min())for x in z)
    # The negative control must never extend the source horizon beyond the active task.
    hi=min(int(x.max())for x in z)
    a=datetime.fromtimestamp(lo,ETC).date()-PREFIX*STEP
    b=datetime.fromtimestamp(hi,ETC).date()
    out=[]
    d=a+timedelta(days=(5-a.weekday())%7)
    while d+STEP<b:
        out.append(d);d+=STEP
    assert len(out)==len(set(link(d)for d in out))
    return tuple(out)


def config():
    return dict(code=sha(Path(__file__)),seed=SEED,schedule=sha(SETUP),
          days=digest([d.isoformat()for d in days()]),sample=EXAMPLE,
          calendar=WEEKS,max_bytes=SIZE,prefix_weeks=PREFIX)


def path(d):return RAW/('clinical_'+d.isoformat()+'.gz')


def retrieve(s,u):
    for step in range(5):
        sleep(.85+2**step-1)
        try:
            with s.get(u,timeout=(10,30),allow_redirects=False,stream=True)as r:
                if r.status_code in (404,410):return r.status_code,'',b''
                r.raise_for_status()
                if r.status_code!=200 or r.url!=u:raise ValueError('unverified redirect')
                body=bytearray()
                for x in r.iter_content(65536):
                    body.extend(x)
                    if len(body)>SIZE:raise ValueError('response too large')
                if not body or b'<table'not in body.lower():raise ValueError('no table')
                return r.status_code,r.headers.get('Last-Modified',''),bytes(body)
        except (requests.RequestException,ValueError)as err:
            print(utc(),step+1,u,type(err).__name__,str(err)[:100],flush=True)
            if step==4:raise


def verify(d):
    f=path(d);r=read(f.with_suffix('.json'))
    assert r['date']==str(d)and r['url']==link(d)and r['code']in (200,404,410)
    if r['code']==200:
        assert r['file']==sha(f)and r['content']==hashkey(gzip.decompress(f.read_bytes()))
    else:assert not r['content']and not r['file']
    return r


def acquire(d,s,offline):
    f=path(d);g=f.with_suffix('.json');now=monotonic()
    if not g.exists():
        assert not offline
        status,modified,b=retrieve(s,link(d))
        if status==200:save(f,gzip.compress(b,mtime=0))
        publish(g,dict(date=str(d),url=link(d),code=status,modified=modified,
                   file=sha(f)if b else '',content=hashkey(b)if b else '',size=len(b),
                   utc=utc(),seconds=monotonic()-now))
    return verify(d)


@lru_cache(1)
def closed():
    log=read(NOTE);assert log['cfg']==config()and log['table']==sha(NOTE.with_suffix('.csv'))
    assert log['files']=={str(d):sha(path(d).with_suffix('.json'))for d in days()}
    return log


def run(offline=False):
    if NOTE.exists():print(closed()['counts']);return
    tic=monotonic();cfg=config();counts=Counter();files={};rows=[]
    assert not (OUT/'frozen.json').exists()
    with requests.Session()as s:
        s.trust_env=False
        for d in days():
            r=acquire(d,s,offline);rows.append(r)
            counts[str(r['code'])]+=1
            files[str(d)]=sha(path(d).with_suffix('.json'))
            print(utc(),len(rows),len(days()),d,r['code'],r['modified'],flush=True)
    publish(NOTE,dict(cfg=cfg,counts=dict(counts),files=files,table=table(NOTE.with_suffix('.csv'),rows),
          seconds=monotonic()-tic,total_fetch_seconds=sum(q['seconds']for q in rows),utc=utc()))
    print(closed()['counts'])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--offline',action='store_true')
    run(**vars(p.parse_args()))
