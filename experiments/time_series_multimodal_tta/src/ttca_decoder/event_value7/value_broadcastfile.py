"""Cache exactly the union of forecast-aligned broadcast days. No outcomes or model calls."""
from value_data import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,save_npz,digest,
    monotonic,utc,data,table,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC)
from value_sources import save
from datetime import datetime,timezone
from hashlib import sha256
import os,gzip,requests,time,re
from fcntl import flock,LOCK_EX,LOCK_NB

SOURCE='https://data.gdeltproject.org/gdeltv3/iatv/ngrams/'
SPECIFICATION='https://blog.gdeltproject.org/announcing-the-television-news-ngram-datasets-tv-ngram/'
CHANNELS=('KGO','CNN')
HOME=CACHE/'aired'
LABEL=OUT/'aired'
HALF=1800
WAIT=900
LATE=3*DAY
DELAY=DAY
UTC=timezone.utc
SIZE=8*1024*1024
RETRIES=5
ZERO=0


def view(ts,rule):
    """Half-open interval of UTC broadcast bucket starts. Strict delay, not after-the-fact release."""
    if rule=='indexed':
        # Last full UTC day with strictly more than the source's stated 72h archive buffer.
        high=(ts-LATE-1)//DAY*DAY
    else:
        wait={'aired':WAIT,'slow':DELAY}[rule]
        high=(ts-wait-1)//HALF*HALF
    return high-DAY,high


def needed(t):
    d=data(t)
    for i in np.flatnonzero(d['source']!='support'):
        for rule in ('aired','indexed','slow'):
            a,b=view(int(d['times'][i]),rule)
            assert b>a>0
            yield from range(a//DAY,(b-1)//DAY+1)


@lru_cache(1)
def calendar():
    return sorted({int(j*DAY)for t in TASKS for j in needed(t)})


def date(ts):return datetime.fromtimestamp(int(ts),UTC).strftime('%Y%m%d')
def name(k,day):return date(day)+'.'+k+'.1gram.txt.gz'
def archive(k,day):return HOME/k/name(k,day)
def registry(k):return HOME/k/('FILELIST-'+k+'.TXT')
def mark(k):return LABEL/k/'received.json'


def portions(p):
    raw=gzip.decompress(p)
    if len(raw)>SIZE*8:raise ValueError('oversize')
    return raw


def listed(bin_,k):
    keys=set()
    for row in bin_.decode().splitlines():
        line=row.strip().replace('http://','https://',1)
        if line.startswith(SOURCE):
            key=line[len(SOURCE):]
            if re.fullmatch('[0-9]{8}[.]'+k+'[.]1gram[.]txt[.]gz',key):
                keys.add(key)
    if len(keys)<500:raise ValueError('incomplete station list')
    return keys


def verify(a,p,k):
    if not 0<len(a)<SIZE:raise ValueError('bad file size')
    if p==registry(k):listed(a,k)
    else:
        content=portions(a)
        if content:
            st=p.name.split('.')[0].encode()+b'\t'+k.encode()+b'\t'
            if not content.startswith(st):raise ValueError('unexpected date or station')
    return sha256(a).hexdigest()


def fetch(s,p,k,offline):
    if p.exists():return sha(p)
    if offline:raise FileNotFoundError(p)
    for i in range(RETRIES):
        try:
            with s.get(SOURCE+p.name,timeout=(12,30),stream=True,allow_redirects=False)as r:
                if r.status_code!=200:raise RuntimeError('status '+str(r.status_code))
                b=bytearray()
                for v in r.iter_content(131072):
                    b.extend(v)
                    if len(b)>=SIZE:raise ValueError('oversize')
            h=verify(b,p,k)
            tmp=p.with_suffix(p.suffix+'.partial')
            tmp.write_bytes(b)
            assert not p.exists()
            tmp.rename(p)
            return h
        except (requests.RequestException,RuntimeError,ValueError,OSError,EOFError)as e:
            print(utc(),p.name,i,type(e).__name__,str(e)[:112],flush=True)
            if i+1==RETRIES:raise
            time.sleep(2**i)


def config(k):
    return dict(module=sha(Path(__file__)),seed=SEED,source=SOURCE,provider=k,
             early=WAIT,late=LATE,slow=DELAY,half=HALF,decisions=sha(SETUP),
             needed=digest(calendar()),documents=SPECIFICATION)


def catalog(k):
    m=read(mark(k))
    assert m['config']==config(k)and m['listing']==sha(registry(k))
    assert len(m['missing'])+len(m['files'])==len(calendar())
    return m


def run(k,offline):
    t=monotonic();cfg=config(k);f=mark(k)
    if f.exists():
        for key,v in catalog(k)['files'].items():assert sha(HOME/k/key)==v
        return
    p=registry(k);p.parent.mkdir(parents=True,exist_ok=True)
    with (p.parent/'channel.lock').open('a')as l,requests.Session()as s:
        flock(l,LOCK_EX|LOCK_NB);s.trust_env=False
        listing=fetch(s,p,k,offline)
        keys=listed(p.read_bytes(),k)
        missing=[];files={};amount=0;count=0
        print(utc(),k,'expected',len(calendar()),'listed',len(keys),flush=True)
        for i,day in enumerate(calendar(),1):
            item=archive(k,day)
            if item.name not in keys:
                missing.append(item.name)
                continue
            cached=item.exists()
            files[item.name]=fetch(s,item,k,offline)
            amount+=item.stat().st_size
            if not cached:count+=1
            if i<=2 or i%25==0:
                print(utc(),k,i,date(day),count,'new',len(files),'files',amount,
                      'elapsed',round(monotonic()-t,2),flush=True)
        publish(f,dict(config=cfg,listing=listing,files=files,missing=missing,bytes=amount,
               utc=utc(),seconds=monotonic()-t))
        print(utc(),k,len(files),'missing',len(missing),amount,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('channel',choices=CHANNELS)
    p.add_argument('--offline',action='store_true')
    a=p.parse_args();run(a.channel,a.offline)
