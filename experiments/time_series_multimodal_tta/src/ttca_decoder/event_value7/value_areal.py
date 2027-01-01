"""Day-ahead public rainfall forecast editions. No issuer timestamp is inferred from a migrated HTTP file."""
from value_mosaic import (OUT,CACHE,SETUP,TASKS,PARTS,data,positions,ArgumentParser,Counter,Path,read,sha,
           digest,publish,utc,monotonic,locations,REGIONS,clocks,save,SESSION,hashkey,datetime,timezone,
           BytesIO,Image,sleep,flock,LOCK_EX,LOCK_NB,requests,os)
from value_data import SEED,DAY

STORE=CACHE/'raw/areal'
ROOT=OUT/'archive/areal'
ENDPOINT='https://www.wpc.ncep.noaa.gov/archives/qpf/'
INFO=ENDPOINT+'get_qpf_images.php'
CYCLE=18
MINIMUM=1.75
TYPES={1:'94q',2:'98q'}
MODES=('daily','deferred','comparison')


def target(mode):
    if mode=='daily':return [(x,1) for x in clocks()]
    late=set()
    for t in TASKS:
        if not set(locations(t))&set(REGIONS):continue
        z=data(t)
        for s in PARTS:
            for i in positions(t,s):
                delta=int(z['start'][i]-z['times'][i])
                assert delta in (0,DAY)
                if delta:late.add(int(z['start'][i]))
    if mode=='deferred':return [(x,2)for x in sorted(late)]
    if mode=='comparison':return [(x,2)for x in clocks()if x not in late]
    raise ValueError(mode)


def address(start,horizon):
    assert start%DAY==0 and horizon in TYPES
    day=datetime.fromtimestamp(start-horizon*DAY,timezone.utc).strftime('%Y%m%d')
    return ENDPOINT+day+'/fill_'+TYPES[horizon]+'wbg_'+day+str(CYCLE)+'.gif'


def path(start,horizon):
    return STORE/address(start,horizon).rsplit('/',1)[-1]


def inspect(raw):
    if not raw.startswith(b'GIF8'):return 'not a gif'
    with Image.open(BytesIO(raw))as f:
        if f.n_frames!=1 or f.size!=(750,562):return 'unknown layout'
        f.verify()
    return 'archived'


def retrieve(start,horizon):
    url=address(start,horizon)
    dest=path(start,horizon)
    evidence=dest.with_suffix('.json')
    if evidence.exists():
        r=read(evidence)
        assert r['url']==url and r['start']==start and r['horizon']==horizon
        if r['status']!='missing':
            assert r['sha']==sha(dest)and r['status']==inspect(dest.read_bytes())
        return r,True
    prior=CACHE/'scratch'/'wpc'/dest.name
    row=dict(url=url,start=start,horizon=horizon)
    if prior.is_file() and prior.with_suffix('.json').is_file():
        side=read(prior.with_suffix('.json'))
        assert side['url']==url
        raw=prior.read_bytes()
        modified=side['time']
        reused=True
    else:
        for pause in (0.,8.,24.):
            sleep(pause)
            tick=monotonic()
            try:
                with SESSION.get(url,timeout=(10,22),allow_redirects=False) as res:
                    if res.status_code in (403,429):raise RuntimeError('access unavailable '+str(res.status_code))
                    if res.status_code==404:
                        out=dict(row,status='missing',utc=utc())
                        save(evidence,out)
                        return out,False
                    if res.status_code!=200:raise requests.RequestException('HTTP '+str(res.status_code))
                    if len(res.content)>2000000:raise ValueError('unexpected content')
                    raw=res.content
                    modified=res.headers.get('Last-Modified')
                    reused=False
                    break
            except requests.RequestException:
                if pause==24.:raise
            finally:sleep(max(0.,MINIMUM-monotonic()+tick))
    row.update(status=inspect(raw),sha=hashkey(raw),http_modified=modified,utc=utc())
    if row['status']=='not a gif':raise ValueError('unexpected response')
    save(dest,raw)
    save(evidence,row)
    return row,reused


def flag(mode):return ROOT/mode/'inventory.json'


def collect(mode):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    start=monotonic()
    keys=target(mode)
    info=dict(service=INFO,seed=SEED,release=sha(Path(__file__)),clock=sha(SETUP),
              mode=mode,requests=digest(keys),minimum_gap=MINIMUM,count=len(keys))
    dest=flag(mode)
    if dest.exists():
        assert read(dest)['spec']==info
        return
    assert not (OUT/'frozen.json').exists()
    STORE.mkdir(parents=True,exist_ok=True)
    with (STORE/'download.lock').open('a+')as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        n=0;rows=[];stats=Counter()
        for i,(ts,h) in enumerate(keys):
            record,used=retrieve(ts,h)
            n+=used;stats[record['status']]+=1
            rows.append(record)
            if i<3 or (i+1)%32==0 or i==len(keys)-1:
                print(utc(),mode,i+1,'of',len(keys),dict(stats),'reused',n,'seconds',round(monotonic()-start,1))
        publish(dest,dict(spec=info,items=rows,utc=utc(),seconds=monotonic()-start,counts=dict(stats),reused=n))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=MODES)
    collect(p.parse_args().mode)
