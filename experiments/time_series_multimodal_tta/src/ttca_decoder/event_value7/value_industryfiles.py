"""Get sector ETF bars and equity index futures from separately named tables. No continuous-level assumptions."""
from value_positionfiles import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,save,
    requests,time,re)
from value_crossmarket import REVISION,DATASET,INDEX,lookup,fetch,UNIT,call
import value_crossmarket,tempfile,os
from value_objectread import ExitStack,Split
import value_objectread
from fcntl import flock,LOCK_EX,LOCK_NB

SOURCE='https://www.sec.gov/Archives/edgar/data/1064641/000119312519019003/d685543d485bpos.htm'
NAMES={'XLC':'communication services','XLY':'consumer discretionary','XLP':'consumer staples',
       'XLE':'energy','XLF':'financials','XLV':'health care','XLI':'industrial','XLB':'materials',
       'XLRE':'real estate','XLK':'technology','XLU':'utilities'}
FUTURES={'ES':'E-mini S&P 500','NQ':'E-mini Nasdaq-100'}
ASSETS={**FUTURES,**NAMES}
ARCHIVE=REPO/'industry'
AREA=ROOM/'industry'
STAMP=AREA/'archive.json'
MAX_BYTES=96*1024**2


def source(k):
    if k in NAMES:return 'data/stocks/1m/'+k[0]+'/'+k+'.parquet'
    if k in FUTURES:return 'data/futures/1m/'+k+'.parquet'
    raise KeyError(k)


def file(k):
    assert k in ASSETS
    return ARCHIVE/(k+'.parquet')


def config():
    return dict(source=sha(Path(__file__)),seed=SEED,dataset=DATASET,revision=REVISION,assets=ASSETS,
          members=SOURCE,block=UNIT,max_bytes=MAX_BYTES,loader=sha(Path(value_crossmarket.__file__)),
          split=sha(Path(value_objectread.__file__)))


def check(k):
    dest=file(k)
    a=read(dest.with_suffix('.json'))
    assert a['path']==source(k)and a['revision']==REVISION and a['repository']==DATASET
    assert dest.stat().st_size==a['size']<=MAX_BYTES and sha(dest)==a['sha256']
    return a


def collect(s,k,offline):
    start=monotonic();dest=file(k);p=dest.with_suffix('.json')
    if not p.exists():
        if offline:raise FileNotFoundError(p)
        save(p,call(lambda:lookup(s,source(k)),k))
    a=read(p)
    assert a['revision']==REVISION and a['path']==source(k)and a['repository']==DATASET
    size=a['size'];assert 0<size<=MAX_BYTES
    if not dest.exists():
        if offline:raise FileNotFoundError(dest)
        directory=ARCHIVE/(k+'_ranges')
        pieces=[]
        for i in range(0,size,UNIT):
            j=min(size,i+UNIT)
            part=directory/str(i)
            if not part.exists():
                save(part,call(lambda:fetch(s,a,i,j),k))
                time.sleep(.25)
            assert part.stat().st_size==j-i
            pieces.append(part)
        with tempfile.NamedTemporaryFile(dir=ARCHIVE,delete=False)as f:
            for part in pieces:f.write(part.read_bytes())
        try:
            if sha(Path(f.name))!=a['sha256']:raise ValueError('content digest '+k)
            os.link(f.name,dest)
        finally:os.unlink(f.name)
    assert check(k)==a
    receipt=AREA/(k+'.json')
    if not receipt.exists():publish(receipt,dict(spec=config(),data=a,utc=utc(),seconds=monotonic()-start))
    assert read(receipt)['data']==a and read(receipt)['spec']==config()
    # Retain the verified complete file; only discard duplicate temporary transfers.
    for part in (ARCHIVE/(k+'_ranges')).glob('[0-9]*'):
        if part.name.isdigit():part.unlink()
    return sha(receipt)


@lru_cache(1)
def verify():
    r=read(STAMP)
    assert r['spec']==config()
    for k in ASSETS:
        p=AREA/(k+'.json')
        assert sha(p)==r['files'][k]and read(p)['data']==check(k)


def run(offline):
    tic=monotonic();spec=config()
    if STAMP.exists():verify();return
    ARCHIVE.mkdir(exist_ok=True,parents=True)
    files={};errors={}
    with (ARCHIVE/'transfer.lock').open('a')as lock,ExitStack()as stack:
        client=Split(stack)
        flock(lock,LOCK_EX|LOCK_NB)
        for k in ASSETS:
            try:files[k]=collect(client,k,offline)
            except (requests.RequestException,RuntimeError)as e:
                errors[k]=type(e).__name__;print(utc(),k,'deferred',errors[k],flush=True)
                continue
            print(utc(),k,len(files),file(k).stat().st_size,round(monotonic()-tic,1),flush=True)
        if errors:raise RuntimeError(errors)
        publish(STAMP,dict(spec=spec,files=files,utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--offline',action='store_true')
    run(p.parse_args().offline)
