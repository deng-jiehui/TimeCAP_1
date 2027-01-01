"""Raw NWS terminal forecasts, with initial condition, complete validity and amendment information."""
from value_data import (OUT,SEED,SEEDS,TASKS,SETUP,Path,CACHE,DAY,read,sha,digest,publish,
         table,lru_cache,monotonic,ArgumentParser,Counter,defaultdict,data,np,utc)
from value_local import AIR
from value_sources import save
from datetime import datetime,date,timezone,timedelta
from time import sleep
from hashlib import sha256
import requests,io,re,zipfile,os

ADDRESS='https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py'
PORTS=tuple(sorted(set(sum(AIR.values(),[]))))
FILES=CACHE/'terminals/raw'
ROOT=OUT/'terminals'
MARK=ROOT/'download.json'
FMT='%Y%m%d%H%M'
UTC=timezone.utc
H=3600


def batches():
    # The connector is independent of the predictor. Do not fetch any date in the validation/test years.
    for port in PORTS:
        dates=[data(t)['times'][data(t)['source']!='support'] for t in TASKS if port in AIR.get(t,())]
        clocks=np.concatenate(dates)
        a=datetime.fromtimestamp(int(min(clocks))-DAY,UTC).date()
        stop=datetime.fromtimestamp(int(max(clocks)),UTC).date()+timedelta(days=1)
        while a<stop:
            b=min(stop,a+timedelta(days=150))
            yield port,a,b
            a=b


def name(port,start,end):return FILES/f'TAF{port[1:]}_{start}_{end}.zip'


def members(payload,port,a,b):
    prefix='TAF'+port[1:]+'_'
    with zipfile.ZipFile(io.BytesIO(payload))as z:
        entries=z.infolist()
        if not 0<len(entries)<9999:raise ValueError('truncated or absent')
        for entry in entries:
            f=entry.filename
            if not f.startswith(prefix)or entry.file_size>200000:raise ValueError(f[:80])
            t=datetime.strptime(f[len(prefix):len(prefix)+12],FMT).replace(tzinfo=UTC)
            if t.date()==b and t.time()==datetime.min.time():continue
            if not a<=t.date()<b:raise ValueError(f)
            yield f,int(t.timestamp()),z.read(entry)


def inspect(payload,port,a,b):
    h=sha256();n=0
    for f,t,v in members(payload,port,a,b):
        h.update(f.encode()+b'\0'+v+b'\0');n+=1
    if n==0:raise ValueError('empty')
    return dict(content=h.hexdigest(),n=n)


def download(client,port,a,b,offline):
    f=name(port,a,b);out=f.with_suffix('.json')
    args=dict(pil='TAF'+port[1:],fmt='zip',sdate=f'{a}T00:00Z',edate=f'{b}T00:00Z',limit=9999,order='asc')
    url=requests.Request('GET',ADDRESS,params=args).prepare().url
    tic=monotonic()
    if not f.exists():
        if offline or out.exists():raise FileNotFoundError(f)
        for i in range(5):
            try:
                r=client.get(url,timeout=(10,72),allow_redirects=False);r.raise_for_status()
                data_=r.content;inspect(data_,port,a,b)
                break
            except (requests.RequestException,ValueError,zipfile.BadZipFile)as error:
                print(utc(),f.name,type(error).__name__,i)
                if i==4:raise
                sleep(2**i)
        save(f,data_);sleep(.4)
    row=inspect(f.read_bytes(),port,a,b)
    expected=dict(url=url,sha256=sha(f),**row)
    if not out.exists():publish(out,dict(spec=expected,utc=utc(),seconds=monotonic()-tic))
    assert read(out)['spec']==expected
    return dict(port=port,from_=str(a),to=str(b),file=f.name,**expected)


def settings():
    return dict(code=sha(Path(__file__)),inputs=sha(SETUP),seed=SEED,seeds=list(SEEDS),ports=list(PORTS))


def run(offline):
    tic=monotonic();cfg=settings()
    if MARK.exists():validate();return
    assert not (OUT/'frozen.json').exists()
    items=[]
    with requests.Session()as client:
        client.trust_env=False
        client.headers['User-Agent']='TimeCAP historical forecast verification research'
        for port,a,b in batches():
            row=download(client,port,a,b,offline)
            items.append(row);print(utc(),row['file'],row['n'],sum(x['n']for x in items),flush=True)
    publish(MARK,dict(cfg=cfg,items=items,total=sum(x['n']for x in items),utc=utc(),seconds=monotonic()-tic))
    validate()


def validate():
    meta=read(MARK);assert meta['cfg']==settings()
    for r,args in zip(meta['items'],batches(),strict=True):
        f=name(*args)
        assert f.name==r['file']and sha(f)==r['sha256']
    print(utc(),len(meta['items']),'raw archives',meta['total'],'issues')


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true');run(p.parse_args().offline)
