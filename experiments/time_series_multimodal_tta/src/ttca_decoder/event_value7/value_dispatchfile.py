"""Freeze a sparse sample of the GDELT 2.0 event stream by training-side decision time."""
from value_broadcastfile import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,
    monotonic,utc,data,lru_cache,Counter,defaultdict,ArgumentParser,DAY,UTC,os,requests,time,re,
    flock,LOCK_EX,LOCK_NB,datetime,sha256)
from value_wordwire import cuts
from email.utils import parsedate_to_datetime
from hashlib import md5
from zipfile import ZipFile,BadZipFile
from io import BytesIO

PUBLIC='https://data.gdeltproject.org/gdeltv2/'
DOCS='https://data.gdeltproject.org/documentation/GDELT-Event_Codebook-V2.0.pdf'
INDEX='masterfilelist.txt'
INCEPTION=1425168000
BUCKET=15*60
HOLD=60*60
OFFSETS=(0,20*BUCKET)
HOME=CACHE/'dispatch'
LABEL=OUT/'dispatch'
TABLE=HOME/'exports'
CATALOG=LABEL/'listing.json'
CHECKED=LABEL/'complete.json'
LIMIT=6_000_000
CAP=48_000_000
ATTEMPTS=5


def issued(cut,offset):
    # Strictly more than one hour for the newer file, six hours for the reference file.
    assert offset in OFFSETS
    return ((int(cut)-HOLD-1)//BUCKET)*BUCKET-offset


def stamp(t):return datetime.fromtimestamp(int(t),UTC).strftime('%Y%m%d%H%M%S')
def name(t):return stamp(t)+'.export.CSV.zip'


@lru_cache(1)
def calendar():
    return sorted({issued(b,j)for b in cuts()for j in OFFSETS if issued(b,j)>=INCEPTION})


def setup():
    return dict(source=PUBLIC,notes=DOCS,code=sha(Path(__file__)),seed=SEED,
        lock=sha(SETUP),needs=digest(calendar()),release=HOLD,interval=BUCKET,offsets=list(OFFSETS),
        start=INCEPTION,seconds=DAY)


def raw(blob,key):
    if not 0<len(blob)<=LIMIT:raise ValueError('oversize')
    with ZipFile(BytesIO(blob))as z:
        keys=z.infolist()
        if len(keys)!=1 or keys[0].filename!=key[:-4]or not 0<keys[0].file_size<=CAP:
            raise ValueError('unexpected file')
        return z.read(keys[0])


def listing(s,cfg,offline):
    if not CATALOG.exists():
        if offline:raise FileNotFoundError(CATALOG)
        need={name(b)for b in calendar()};found={};doubles=0
        aliases=(PUBLIC.encode(),PUBLIC.replace('https:','http:').encode())
        for i in range(ATTEMPTS):
            try:
                found={};doubles=0;n=0
                with s.get(PUBLIC+INDEX,stream=True,timeout=(15,45),allow_redirects=False)as r:
                    if r.status_code!=200:raise ValueError('index status '+str(r.status_code))
                    for line in r.iter_lines(131072):
                        n+=len(line)
                        if n>400_000_000:raise ValueError('unexpected size')
                        if not line.endswith(b'.export.CSV.zip'):continue
                        cols=line.split()
                        if len(cols)!=3 or not cols[-1].startswith(aliases):continue
                        f=cols[-1].rsplit(b'/',1)[-1].decode()
                        if f not in need:continue
                        sig=cols[1].decode().lower()
                        if not re.fullmatch('[0-9a-f]{1,32}',sig):raise ValueError('unrecognized checksum')
                        pair=[int(cols[0]),sig.zfill(32)]
                        if f in found and pair!=found[f]:doubles+=1
                        found[f]=pair
                if len(found)<len(need)*.8:raise ValueError('short index')
                break
            except (requests.RequestException,OSError,ValueError)as e:
                if i+1==ATTEMPTS:raise
                print(utc(),'inventory',i,str(e)[:100],flush=True)
                time.sleep(2**i)
        publish(CATALOG,dict(cfg=cfg,found=found,duplicates=doubles,missing=sorted(need-set(found)),utc=utc()))
    m=read(CATALOG)
    assert m['cfg']==cfg
    return m


def payload(blob,key,pair):
    if len(blob)!=pair[0]or md5(blob).hexdigest()!=pair[1]:raise ValueError('listing disagreement')
    return raw(blob,key)


def get(s,key,pair,offline):
    f=TABLE/key;m=f.with_suffix('.info')
    if m.exists():
        a=read(m);assert a['expected']==pair
        if a['reason']=='stored':assert a['digest']==sha(f)
        else:assert not f.exists()
        return a
    if offline:raise FileNotFoundError(f)
    for i in range(ATTEMPTS):
        try:
            with s.get(PUBLIC+key,stream=True,timeout=(10,25),allow_redirects=False)as r:
                if r.status_code in (404,410):
                    if i<1:raise ValueError('missing on first read')
                    a=dict(expected=pair,reason='absent',status=r.status_code)
                    break
                if r.status_code!=200:raise RuntimeError('status '+str(r.status_code))
                updated=r.headers.get('Last-Modified')
                modified=int(parsedate_to_datetime(updated).timestamp())if updated else None
                b=bytearray()
                for v in r.iter_content(131072):
                    b.extend(v)
                    if len(b)>LIMIT:raise ValueError('oversize')
            payload(b,key,pair)
            if f.exists():assert f.read_bytes()==b
            else:
                partial=f.with_suffix('.part')
                partial.write_bytes(b)
                partial.rename(f)
            a=dict(expected=pair,reason='stored',digest=sha256(b).hexdigest(),modified=modified)
            break
        except (requests.RequestException,RuntimeError,ValueError,OSError,EOFError,BadZipFile)as e:
            print(utc(),key,i,type(e).__name__,str(e)[:90],flush=True)
            if i+1==ATTEMPTS:
                if str(e)=='listing disagreement':
                    a=dict(expected=pair,reason='listing_disagreement')
                    break
                raise
            time.sleep(2**i)
    publish(m,a)
    return a


def verify():
    m=read(CHECKED)
    assert m['cfg']==setup()and sha(CATALOG)==m['inventory']
    assert len(m['files'])+len(m['missing'])==len(calendar())
    return m


def run(offline):
    tic=monotonic();cfg=setup();TABLE.mkdir(exist_ok=True,parents=True)
    with (TABLE/'exclusive.lock').open('a')as lock,requests.Session()as s:
        flock(lock,LOCK_EX|LOCK_NB);s.trust_env=False
        if CHECKED.exists():
            m=verify()
            for key,x in m['files'].items():assert x['digest']==sha(TABLE/key)
            return
        print(utc(),'initial',len(calendar()),flush=True)
        m=listing(s,cfg,offline);files={};loss={k:'unlisted'for k in m['missing']}
        print(utc(),len(m['found']),'listed, absent',len(loss),'replaced',m['duplicates'],flush=True)
        def column(j):return sum(y['expected'][0]for y in j.values())
        for i,(key,pair)in enumerate(sorted(m['found'].items()),1):
            a=get(s,key,pair,offline)
            if a['reason']=='stored':files[key]=a
            else:loss[key]=a['reason']
            if i%40==0 or i<3:print(utc(),i,key,len(files),len(loss),column(files),round(monotonic()-tic,1),flush=True)
        assert len(files)+len(loss)==len(calendar())
        publish(CHECKED,dict(cfg=cfg,inventory=sha(CATALOG),files=files,missing=loss,
             total=column(files),seconds=monotonic()-tic,utc=utc()))
        print(utc(),'finished',len(files),len(loss),column(files),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--offline',action='store_true')
    run(p.parse_args().offline)
