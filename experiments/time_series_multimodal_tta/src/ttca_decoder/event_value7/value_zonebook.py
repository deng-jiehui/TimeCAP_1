"""Complete historical Area Forecast Matrices. Read the public archive once, including explicit empty batches."""
from value_data import (SEED,SEEDS,SETUP,TASKS,np,OUT,CACHE,Path,read,sha,publish,table,utc,
      monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,data)
from value_sources import save
from value_matrix import PIL
from value_terminals import ADDRESS
import gzip,io,zipfile,requests,re
from datetime import date,timedelta,datetime,timezone
from hashlib import sha256
from time import sleep

HEADERS={'OKX':('NYZ072','New York City'),'MTR':('CAZ006','San Francisco'),'HGX':('TXZ213','Houston')}
OFFICES=tuple(sorted(HEADERS))
BASE=OUT/'archive'/'area_matrix'
PRIVATE=CACHE/'area_matrix'
RAW=PRIVATE/'original'
NOTE=BASE/'complete.json'
NOTICE='https://www.weather.gov/media/notification/dir/AFM_Specifications.pdf'
SIZE=14
MAX_BYTES=48*1024**2
DELAY=0.9


def periods(first,last,length):
    assert first<last and length>0
    day=first
    while day<last:
        finish=min(last,day+timedelta(days=length))
        yield day,finish
        day=finish


@lru_cache(1)
def coverage():
    dates=[]
    for task,station in PIL.items():
        assert station[:3]=='PFM'and station[-3:]in OFFICES
        z=data(task)
        dates.extend(z['times'][z['source']!='support'])
    a=datetime.fromtimestamp(int(min(dates)),timezone.utc)
    b=datetime.fromtimestamp(int(max(dates)),timezone.utc)
    assert not(b.hour or b.minute or b.second)
    return a.date()-timedelta(days=2),b.date()


def requested(office,a,b):
    assert office in OFFICES and a<b
    return requests.Request('GET',ADDRESS,params=dict(pil='AFM'+office,fmt='zip',
        sdate=f'{a}T00:00Z',edate=f'{b}T00:00Z',limit=9999,order='asc')).prepare().url


def name(office,a,b):return RAW/f'AFM{office}_{a}_{b}.gz'


def entries(raw,office,a,b):
    with zipfile.ZipFile(io.BytesIO(raw))as f:
        rows=f.infolist()
        if len(rows)>=9999 or sum(x.file_size for x in rows)>MAX_BYTES:raise ValueError('truncated')
        for info in rows:
            k=info.filename
            q=re.fullmatch(r'AFM'+office+r'_(\d{12})(?:_\d+)?\.txt',k)
            if not q or not 0<info.file_size<600000:raise ValueError(str(k)[:100])
            t=datetime.strptime(q[1],'%Y%m%d%H%M')
            if t.date()==b and not (t.hour or t.minute):continue
            if not a<=t.date()<b:raise ValueError('date range')
            yield k,t,f.read(info)


def inspect(raw,office,a,b):
    h=sha256();n=0
    for k,t,v in entries(raw,office,a,b):
        h.update(k.encode('ascii')+b'\0'+v+b'\0');n+=1
    return dict(files=n,content=h.hexdigest(),original=sha256(raw).hexdigest(),size=len(raw))


def receive(s,office,a,b,url):
    for attempt in range(5):
        try:
            with s.get(url,timeout=(15,90),stream=True,allow_redirects=False)as r:
                r.raise_for_status()
                if r.status_code!=200:raise ValueError('unexpected redirect')
                body=bytearray()
                for buf in r.iter_content(1024*256):
                    body.extend(buf)
                    if len(body)>MAX_BYTES:raise ValueError('large response')
            d=bytes(body);inspect(d,office,a,b)
            return d
        except (requests.RequestException,zipfile.BadZipFile,ValueError,EOFError)as error:
            print(utc(),office,a,b,attempt,type(error).__name__,str(error)[:135],flush=True)
            if attempt==4:raise
            sleep(2**(attempt+1))


def acquire(s,office,a,b,offline):
    f=name(office,a,b);mark=f.with_suffix('.json')
    start=monotonic()
    url=requested(office,a,b)
    if not f.exists():
        if offline or mark.exists()or NOTE.exists():raise FileNotFoundError(f)
        raw=receive(s,office,a,b,url)
        save(f,gzip.compress(raw,compresslevel=3,mtime=0))
        sleep(DELAY)
    else:raw=gzip.decompress(f.read_bytes())
    spec=dict(url=url,sha=sha(f),office=office,start=str(a),stop=str(b),**inspect(raw,office,a,b))
    if not mark.exists():
        publish(mark,dict(spec=spec,utc=utc(),seconds=monotonic()-start))
    m=read(mark)
    assert spec==m['spec']
    return dict(**spec,receipt=sha(mark),seconds=m['seconds'])


def spec():
    return dict(code=sha(Path(__file__)),seed=SEED,days=SIZE,prior=sha(SETUP),url=ADDRESS,
               offices=list(OFFICES),span=[str(s)for s in coverage()],definition=NOTICE)


def all_parts():
    for a,b in periods(*coverage(),SIZE):
        for office in OFFICES:yield office,a,b


@lru_cache(1)
def verified():
    z=read(NOTE)
    assert z['spec']==spec()and z['table']==sha(NOTE.with_suffix('.csv'))
    for office,a,b in all_parts():
        f=name(office,a,b);mark=f.with_suffix('.json')
        assert z['receipts'][f.name]==sha(mark)and read(mark)['spec']['sha']==sha(f)
    return z


def run(offline=False,sample=False):
    tic=monotonic();meta=spec()
    if NOTE.exists():print(verified()['counts']);return
    frames=[];total=Counter();used={}
    with requests.Session()as s:
        s.trust_env=False
        for o,a,b in all_parts():
            if sample and a!=coverage()[0]:return
            d=acquire(s,o,a,b,offline);frames.append(d)
            total[o]+=d['files'];used[name(o,a,b).name]=d['receipt']
            print(utc(),len(frames),o,a,b,d['files'],d['size'],round(d['seconds'],2),flush=True)
    publish(NOTE,dict(spec=meta,counts=dict(total),receipts=used,table=table(NOTE.with_suffix('.csv'),frames),
        seconds=monotonic()-tic,network_and_checks=sum(d['seconds']for d in frames),utc=utc()))
    print(verified()['counts'])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--sample',action='store_true')
    run(**vars(p.parse_args()))
