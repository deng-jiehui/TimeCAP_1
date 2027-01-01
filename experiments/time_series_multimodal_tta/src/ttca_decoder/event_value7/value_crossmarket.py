"""Immutable minute records for verifying requests about cross-listed exposures or volatility."""
from value_data import (OUT,CACHE,SEED,SEEDS,SPEC,TASKS,SETUP,np,Path,read,sha,digest,monotonic,
                      utc,publish,save_npz,table,ArgumentParser,DAY,lru_cache,Counter,defaultdict,data)
from value_sources import save
from value_tickbook import timeline
from value_barview import open_ as us_open
from value_tapetime import LOCAL_ZONE
from datetime import datetime,timezone,timedelta
from urllib.parse import urlparse
from fcntl import flock,LOCK_EX,LOCK_NB
import hashlib,time,re,json,os,requests

HOST='https://huggingface.co'
DATASET='syncster-data/historical-market-data'
REVISION='eff0dac55d843b3b83caec819efa213021a3e3e5'
STORE=CACHE/'outside_quotes'
AREA=OUT/'public_markets'
UNIT=8*1024**2
ATTEMPTS=5
URL=HOST+'/datasets/'+DATASET+'/resolve/'+REVISION+'/'
INDEX=HOST+'/api/datasets/'+DATASET+'/tree/'+REVISION+'/'
FUNDS={'EWJ':'Japan equity fund traded in the US, measured in USD',
      'DXJ':'Japan currency-hedged equity fund in USD',
      'VXX':'US short-term VIX futures note, not the spot volatility index',
      'VIXY':'US short-term VIX futures fund, not the spot volatility index',
      'SPY':'US large-cap equity fund',
      'EWY':'South Korea equity fund in USD','EWT':'Taiwan equities in USD',
      'FXY':'Japanese yen trust in USD','EEM':'emerging market equities in USD',
      'HYG':'US high-yield corporate bonds','TLT':'US long Treasury bonds',
      'SOXX':'US-listed semiconductor equities','RSP':'equal-weight US large-cap equities'}
YEARS=(2019,2020,2021,2022)
DERIVATIVES={'SPY'+str(y):'US large-cap equity fund option trades by expiration year'for y in YEARS}
GROUPS={'pilot':list(FUNDS)[:5],'peer':list(FUNDS)[5:],'options':list(DERIVATIVES)}
SERVICES={**FUNDS,**DERIVATIVES}


def name(key):
    if key in FUNDS:return 'data/stocks/1m/'+key[0]+'/'+key+'.parquet'
    assert key in DERIVATIVES
    return 'data/options/1m/SPY/'+key[-4:]+'.parquet'


def file(key):return STORE/(key+'.parquet')
def note(key):return STORE/(key+'.json')
def marker(key):return AREA/(key+'.json')


def info(remote):
    d=remote['lfs']
    oid=d['oid'];size=int(d['size'])
    assert remote['type']=='file'and re.fullmatch('[a-f0-9]{64}',oid)and size==remote['size']
    return dict(revision=REVISION,path=remote['path'],sha256=oid,size=size,repository=DATASET)


def verify(key):
    a=read(note(key));assert a['revision']==REVISION and a['path']==name(key) and a['repository']==DATASET
    f=file(key)
    assert f.stat().st_size==a['size']and sha(f)==a['sha256']
    return a


def lookup(client,path):
    uri=INDEX+path.rsplit('/',1)[0]
    with client.get(uri,timeout=(12,30),allow_redirects=False)as response:
        if response.status_code!=200:raise RuntimeError('listing '+str(response.status_code))
        record=next((a for a in response.json()if a['path']==path),None)
        if record is None:raise RuntimeError('instrument not listed')
        return info(record)


def fetch(client,meta,lo,hi):
    # Only large public objects. Signed redirect locations must never be printed or persisted.
    with client.get(URL+meta['path'],allow_redirects=False,stream=True,timeout=(12,30))as response:
        if response.status_code!=302:raise RuntimeError('pointer '+str(response.status_code))
        dst=response.headers['Location'];r=urlparse(dst)
        if r.scheme!='https'or not r.hostname.endswith(('.hf.co','.huggingface.co')):
            raise RuntimeError('unknown object host')
        assert int(response.headers.get('X-Linked-Size',meta['size']))==meta['size']
    headers={'Range':'bytes=%d-%d'%(lo,hi-1),'Accept-Encoding':'identity'}
    with client.get(dst,headers=headers,stream=True,timeout=(14,75),allow_redirects=False)as blob:
        if blob.status_code!=206:raise RuntimeError('object '+str(blob.status_code))
        assert blob.headers['Content-Range']=='bytes %d-%d/%d'%(lo,hi-1,meta['size'])
        buf=blob.content
        if len(buf)!=hi-lo:raise RuntimeError('incomplete range')
        return buf


def call(f,one):
    for j in range(ATTEMPTS):
        try:return f()
        except (requests.RequestException,RuntimeError)as exc:
            kind=str(exc)if type(exc)==RuntimeError else type(exc).__name__
            print(utc(),one,kind,j+1,flush=True)
            if j+1>=ATTEMPTS:raise RuntimeError(one+' '+kind)from None
            time.sleep(min(12,2**j))


def collect(client,key,offline):
    tic=monotonic();a=note(key);file_=file(key)
    if not a.exists():
        if offline:raise FileNotFoundError(key)
        save(a,call(lambda:lookup(client,name(key)),key))
    meta=read(a)
    assert meta['path']==name(key)and meta['revision']==REVISION
    if not file_.exists():
        if offline:raise FileNotFoundError(key)
        cache=STORE/(key+'_parts');cache.mkdir(parents=True,exist_ok=True,mode=0o700)
        parts=[];size=meta['size']
        for lo in range(0,size,UNIT):
            hi=min(lo+UNIT,size);piece=cache/str(lo)
            if not piece.exists():save(piece,call(lambda:fetch(client,meta,lo,hi),key))
            assert piece.stat().st_size==hi-lo
            parts.append(piece)
            print(utc(),key,hi,'of',size,round(monotonic()-tic,1),flush=True)
        import tempfile
        with tempfile.NamedTemporaryFile(dir=STORE,delete=False)as b:
            for v in parts:b.write(v.read_bytes())
        try:
            assert sha(Path(b.name))==meta['sha256']
            os.link(b.name,file_)
        finally:os.unlink(b.name)
        # Only remove the temporary pieces after validation, never a completed download.
        if verify(key)==meta:
            for v in parts:v.unlink()
    a=verify(key);m=marker(key)
    if m.exists():assert read(m)['catalogue']==a
    else:publish(m,dict(catalogue=a,seed=SEED,seeds=list(SEEDS),utc=utc(),description=SERVICES[key],
                   code=sha(Path(__file__)),seconds=monotonic()-tic))
    print(utc(),key,'verified',a['size'],round(monotonic()-tic,2),flush=True)


def main(args):
    STORE.mkdir(exist_ok=True,parents=True,mode=0o700)
    keys=list(dict.fromkeys(x for g in args.products for x in GROUPS.get(g,[g])))
    with (STORE/'index.lock').open('a')as lck,requests.Session()as s:
        flock(lck,LOCK_EX|LOCK_NB)
        for key in keys:collect(s,key,args.offline)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('products',nargs='+',choices=tuple(GROUPS)+tuple(SERVICES))
    p.add_argument('--offline',action='store_true')
    main(p.parse_args())
