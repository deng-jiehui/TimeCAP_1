"""Archived forecast discussions and local climate reports. Only source metadata selects the date range."""
from value_terminals import (SEED,SEEDS,TASKS,OUT,CACHE,SETUP,DAY,AIR,H,FMT,UTC,ADDRESS,date,datetime,
    timedelta,ArgumentParser,sha,sha256,read,Path,publish,digest,utc,table,save,np,data,lru_cache,Counter,
    defaultdict,requests,io,re,zipfile,monotonic,sleep)
from value_footprint import SITES
from value_register import REGIONS,locations
from fcntl import flock,LOCK_EX,LOCK_NB
import value_terminals

QUANT='QPFPFD'
PRODUCTS=(QUANT,'CLINYC','CLIEWR','CLISFO','CLIHOU','CLIJFK','CLILGA','CLIOAK','CLISJC')
CACHE_=CACHE/'dated_products'
ARCHIVE=CACHE_/'wire'
OUTPUT=OUT/'dated_products'
MARK=OUTPUT/'download.json'
MAX=9999
SPAN=120
BEFORE=3
MINUTE=60


def chunks(begin,last,span):
    a=begin
    while a<last:
        b=min(last,a+timedelta(days=span))
        yield a,b
        a=b


def extent():
    z=np.concatenate([data(t)['times'] for t in TASKS if t in AIR])
    a=datetime.fromtimestamp(int(z.min()-BEFORE*DAY),UTC).date()
    b=datetime.fromtimestamp(int(z.max()),UTC).date()
    assert min(z)>0 and max(z)%DAY==0
    return a,b


def batches():
    a,b=extent()
    for k in PRODUCTS:
        for x,y in chunks(a,b,SPAN):yield k,x,y


def file(k,a,b):return ARCHIVE/f'{k}_{a}_{b}.zip'


def address(k,a,b):
    q=dict(pil=k,fmt='zip',sdate=f'{a}T00:00Z',edate=f'{b}T00:00Z',limit=MAX,order='asc')
    return requests.Request('GET',ADDRESS,params=q).prepare().url


def scan(raw,k,a,b):
    prefix=k+'_'
    with zipfile.ZipFile(io.BytesIO(raw))as z:
        items=z.infolist()
        if len(items)>=MAX:raise ValueError('partial archive')
        for j,e in enumerate(items):
            name=e.filename
            if e.is_dir()or not name.startswith(prefix)or e.file_size>250000:raise ValueError(name[:55])
            day=datetime.strptime(name[len(prefix):len(prefix)+12],FMT).replace(tzinfo=UTC)
            if day.date()==b and day.hour==day.minute==0:continue
            if not a<=day.date()<b:raise ValueError('date outside request')
            buf=z.read(e)
            if k.encode() not in buf[:180]:raise ValueError('wrong heading '+name[:70])
            yield j,name,int(day.timestamp()),buf


def inspect(raw,k,a,b):
    checksum=sha256();seen=0
    for _,name,_,buf in scan(raw,k,a,b):
        checksum.update(name.encode()+b'\0'+buf+b'\0');seen+=1
    if k==QUANT and not seen:raise ValueError('missing regular issue')
    return dict(n=seen,content=checksum.hexdigest())


def collect(s,k,a,b,offline):
    path=file(k,a,b);f=path.with_suffix('.json');url=address(k,a,b)
    if not path.exists():
        if f.exists()or offline:raise FileNotFoundError(path)
        for j in range(5):
            try:
                response=s.get(url,timeout=(12,100),allow_redirects=True)
                response.raise_for_status()
                content=response.content
                inspect(content,k,a,b)
                break
            except(requests.RequestException,zipfile.BadZipFile,ValueError)as e:
                print(utc(),path.name,type(e).__name__,str(e)[:120],flush=True)
                if j==4:raise
                sleep(2**j)
        save(path,content)
        sleep(.8)
    row=dict(product=k,start=str(a),until=str(b),url=url,file=path.name,sha=sha(path),
        **inspect(path.read_bytes(),k,a,b))
    if f.exists():assert read(f)['entry']==row
    else:publish(f,dict(utc=utc(),entry=row))
    return row


def config():
    return dict(source=sha(Path(__file__)),input=sha(SETUP),seed=SEED,seeds=list(SEEDS),products=list(PRODUCTS),
          span=SPAN,interval=[str(k)for k in extent()],origin=ADDRESS,encoding='zip')


@lru_cache(1)
def validated():
    m=read(MARK)
    assert m['config']==config()
    for r,args in zip(m['items'],batches(),strict=True):
        f=file(*args)
        assert sha(f)==r['sha']and f.name==r['file']and r['url']==address(*args)
        assert read(f.with_suffix('.json'))['entry']==r
    return m['items']


def raw(k):
    for item in validated():
        if item['product']!=k:continue
        f=ARCHIVE/item['file']
        a,b=date.fromisoformat(item['start']),date.fromisoformat(item['until'])
        for j,name,time,buf in scan(f.read_bytes(),k,a,b):yield f.name,j,time,buf


def run(offline):
    tic=monotonic();cfg=config()
    if MARK.exists():validated();return
    assert not (OUT/'frozen.json').exists()
    ARCHIVE.mkdir(parents=True,exist_ok=True)
    rows=[]
    with requests.Session()as client,(ARCHIVE/'collect.lock').open('a+')as fd:
        flock(fd,LOCK_EX|LOCK_NB)
        client.trust_env=False
        client.headers['User-Agent']='TimeCAP quantitative forecast verification research'
        for args in batches():
            r=collect(client,*args,offline)
            rows.append(r)
            print(utc(),len(rows),r['file'],r['n'],sum(u['n']for u in rows),flush=True)
        publish(MARK,dict(config=cfg,items=rows,counts=table(MARK.with_suffix('.csv'),rows),
                 utc=utc(),seconds=monotonic()-tic))
    validated()


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true');run(p.parse_args().offline)
