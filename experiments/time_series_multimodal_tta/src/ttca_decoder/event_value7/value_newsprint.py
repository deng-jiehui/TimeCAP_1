"""Reproducible, local-only archive of research news captures. Do not publish raw content."""
from value_data import (OUT,CACHE,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,
    np,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from datetime import datetime,timezone
from hashlib import sha1,sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import csv,gzip,lzma,json,os,re,time,requests

DEPOSIT='FelixDrinkall/financial-news-dataset'
PIN='3d87f0a8140d6517619d56ad9014f7f6c68abdcb'
SOURCE=f'https://raw.githubusercontent.com/{DEPOSIT}/{PIN}/data/'
BLOBS={
    2019:('0750cdf3ca418e1bc6953d82f21187578bdcca2f',2226252),
    2020:('17c4c734a41e221baac8faa89805826222b5508b',2175820),
    2021:('21ae39a1f869daff9a033ec6c7db56df4a204ab4',29589304),
    2022:('b495f0674d788dc37d4f1e9b8fe6eb92f6fcbdbc',33106084)}
HOUSE=OUT/'captured_news'
PRIVATE=CACHE/'captured_news'
LOG=HOUSE/'downloaded.json'
ATTEMPTS=4
STEP=1024*256


def filename(year):
    return str(year)+'_processed.json.xz'


def authenticate(path,year):
    fingerprint,n=BLOBS[year]
    if path.stat().st_size!=n:raise ValueError('Unexpected archive size')
    h=sha1(f'blob {n}\0'.encode())
    with path.open('rb')as f:
        while chunk:=f.read(STEP):h.update(chunk)
    if h.hexdigest()!=fingerprint:raise ValueError('Different archive version')
    return sha(path)


def obtain(session,year,offline):
    f=PRIVATE/filename(year);tmp=f.with_suffix('.partial')
    if f.exists():return authenticate(f,year)
    if offline:raise FileNotFoundError(f)
    for attempt in range(ATTEMPTS):
        try:
            with session.get(SOURCE+f.name,timeout=(15,90),stream=True,allow_redirects=False) as r:
                r.raise_for_status()
                if r.status_code!=200:raise RuntimeError('Archive HTTP '+str(r.status_code))
                with tmp.open('wb')as dest:
                    for part in r.iter_content(STEP):
                        dest.write(part)
                        if dest.tell()>BLOBS[year][1]:raise ValueError('Archive grew')
            checksum=authenticate(tmp,year)
            assert not f.exists()
            tmp.rename(f)
            return checksum
        except requests.RequestException as e:
            if (e.response is not None and e.response.status_code in (401,403,404))or attempt+1==ATTEMPTS:raise
            time.sleep(2**attempt)
    raise RuntimeError('Missing archive')


def setting():
    return dict(code=sha(Path(__file__)),source=DEPOSIT,commit=PIN,seed=SEED,
        versions={str(k):list(v)for k,v in BLOBS.items()})


def retrieve(offline):
    began=monotonic()
    PRIVATE.mkdir(mode=0o700,parents=True,exist_ok=True)
    files={}
    with (PRIVATE/'download.lock').open('a+')as lock,requests.Session()as session:
        flock(lock,LOCK_EX|LOCK_NB)
        session.trust_env=False
        for year in BLOBS:
            files[str(year)]=obtain(session,year,offline)
            print(utc(),year,files[str(year)],round(monotonic()-began,1),flush=True)
        if LOG.exists():
            assert read(LOG)['spec']==setting()and read(LOG)['archives']==files
        else:publish(LOG,dict(spec=setting(),archives=files,utc=utc(),seconds=monotonic()-began))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true')
    retrieve(p.parse_args().offline)
