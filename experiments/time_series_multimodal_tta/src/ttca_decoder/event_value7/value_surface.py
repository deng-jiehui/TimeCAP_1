"""Complete the nearest station match for the historical training-only verification archive."""
from value_data import (SEED,SETUP,TASKS,OUT,CACHE,Path,read,sha,publish,table,np,ArgumentParser,monotonic,
            utc,data,digest,DAY,lru_cache,Counter,defaultdict)
from value_nearby import SITES,source,decode,GROUPS,locations,station
from value_sources import SESSION,save,hashkey
from datetime import datetime,timezone
from urllib.parse import urlsplit,parse_qsl,urlencode
import gzip,csv,io

ROOT=OUT/'backcast'
VAULT=CACHE/'verifications'
START='2012-10-01'
STOP='2015-03-25'
REFERENCE='https://mesonet.agron.iastate.edu/request/download.phtml?network=NY_ASOS'
ADDITIONAL=sorted(set(sum(GROUPS.values(),()))-set(SITES))
FIELDS=('station','valid','p01i','wxcodes','tmpf','dwpf','sknt','drct','mslp','vsby','alti','skyc1','skyl1')


def address(port):
    assert port in ADDITIONAL and port.startswith('K')
    orig=source(SITES[0]).with_suffix('').with_suffix('.json')
    base=urlsplit(read(orig)['url'])
    assert base.scheme=='https' and base.hostname=='mesonet.agron.iastate.edu'and base.path=='/cgi-bin/request/asos.py'
    args=[(k,v)for k,v in parse_qsl(base.query) if k not in ('station','year1','year2','month1','month2','day1','day2')]
    for j,when in enumerate((START,STOP),1):
        for k,v in zip(('year','month','day'),when.split('-'),strict=True):args.append((k+str(j),str(int(v))))
    assert ('report_type','3')in args and ('tz','Etc/UTC')in args
    return base._replace(query=urlencode([('station',port[1:]),*args])).geturl()


def bundle(port):return VAULT/(port+'_routine.csv.gz')


def checked(raw,port):
    rows=csv.DictReader(io.StringIO(raw.decode('ascii')))
    assert tuple(rows.fieldnames)==FIELDS
    times={};days=Counter();log=Counter()
    for r in rows:
        day=r['valid'][:10]
        assert START<=day<STOP and r['station']==port[1:]
        ts=int(datetime.fromisoformat(r['valid']).replace(tzinfo=timezone.utc).timestamp())
        if ts in times:
            times[ts]=None
            log['ambiguous']+=1
        else:times[ts]=decode(r)
        days[day]+=1
    ticks=sorted(t for t,v in times.items()if v is not None)
    assert len(days)>800 and len(ticks)>15000
    log['n']=len(ticks);log['days']=len(days);log['rain_mentions']=sum(int(times[t][0])for t in ticks)
    return ticks,times,dict(log)


def obtain(port,offline):
    start=monotonic();f=bundle(port)
    h=f.with_suffix('.json');url=address(port)
    if h.exists():
        d=read(h)
        assert d['url']==url and d['file']==sha(f)
        return
    if f.exists():raw=gzip.decompress(f.read_bytes())
    else:
        if offline:raise FileNotFoundError(f)
        r=SESSION.get(url,timeout=(12,150))
        assert r.url==url and r.status_code==200
        raw=r.content
    _,_,counts=checked(raw,port)
    if not f.exists():save(f,gzip.compress(raw,mtime=0))
    save(h,dict(url=url,start=START,stop=STOP,reference=REFERENCE,seed=SEED,file=sha(f),raw=hashkey(raw),
        counts=counts,utc=utc(),seconds=monotonic()-start))


def receipt(site):
    if site in SITES:return source(site).with_suffix('').with_suffix('.json')
    assert site in ADDITIONAL
    return bundle(site).with_suffix('.json')


@lru_cache(14)
def observations(site):
    if site in SITES:return station(site)
    doc=read(receipt(site));f=bundle(site)
    assert doc['url']==address(site)and doc['file']==sha(f)
    raw=gzip.decompress(f.read_bytes());assert hashkey(raw)==doc['raw']
    ts,rows,counts=checked(raw,site)
    assert doc['counts']==counts
    return ts,rows,doc['url']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    for site in ADDITIONAL:
        obtain(site,a.offline)
        print(utc(),site,read(receipt(site))['counts'])
