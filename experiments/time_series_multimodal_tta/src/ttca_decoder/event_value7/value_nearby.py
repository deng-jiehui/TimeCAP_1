"""Expose earlier public station reports and USD/JPY price dislocations from already verified local archives."""
from value_register import (ROOT,CACHE,OUT,Path,SEED,read,publish,table,sha,save,utc,monotonic,digest,Counter,
       short,listing,NUMBER,json,gzip,signature,stamp,REGIONS,locations,DAY,ArgumentParser,
       np,lru_cache,INDEX,MARK,database,vi,vector_text,storage,META)
from value_data import ROOT as RUNS,PARTS,data,targets
from value_bulletin import GROUPS
from value_literal import literal
from value_marketwire import FIELDS,MINUTE,YEARS,recent
from value_before import HOLD
from value_frontier import limit
from datetime import datetime,timezone
from unittest.mock import patch
from bisect import bisect_right
from collections import defaultdict
import csv,re,urllib.parse,warnings
import value_register,value_marketwire,value_bulletin

PACK=RUNS/'timecap_asof7_delta_k32_h64_c0.1_reg16_s2022-26/inputs'
STORE=ROOT/'observations'
LOCK=STORE/'complete.json'
ACTIVE=CACHE/'nearby.json.gz'
PRICE='USDJPY'
ISSUER='HistData USDJPY'
AGENCY='IEM ASOS'
REPORT='surface observation changes'
TAG='surface_fx_presence'
EMBED=META/(TAG+'.json')
DELAY=30*MINUTE
MAXAGE=120*MINUTE
TOLERANCE=15*MINUTE
KEYS=('station count','rain code fraction','measurable precipitation fraction',
      'mean precip inches','peak precip inches','wet fraction including trace',
      'mean dew point spread F','lowest dew point spread F','mean temperature F','mean wind speed knots',
      'sea level pressure mb','visibility miles','overcast or broken fraction','freezing or snow code fraction')
HEADER=tuple(k+' '+suffix for suffix in ('latest','3h change') for k in KEYS)
SITES=tuple(sorted(p.stem.split('_')[0]for p in (PACK/'air').glob('K???_surface.csv.gz')
                   if p.stem.split('_')[0]in set(sum(GROUPS.values(),()))))


def source(name):return PACK/'air'/(name+'_surface.csv.gz')


def settings():
    return dict(code=sha(Path(__file__)),old=sha(MARK),seed=SEED,age=MAXAGE,delay=DELAY,
        sites={k:sha(source(k).with_suffix('').with_suffix('.json'))for k in SITES},
        tapes={str(y):sha(PACK/'minute'/f'{PRICE}_{y}.json')for y in YEARS},
        adapters=[sha(Path(m.__file__))for m in (value_bulletin,value_marketwire,value_register)])


def number(value):
    try:x=float(value)
    except (TypeError,ValueError):return np.nan
    return x if np.isfinite(x)else np.nan


def decode(r):
    p=number(r['p01i'])
    wet=1. if r['p01i']=='T' else (float(p>0.) if p>=0. else np.nan)
    t=number(r['tmpf']);dp=number(r['dwpf'])
    code=r['wxcodes'].upper()
    rain=bool(re.search(r'RA|DZ',code))
    frozen=bool(re.search(r'SN|FZ|PL|SG',code))
    cloud=r['skyc1']
    covered=float(cloud in ('OVC','BKN','VV'))if cloud not in ('','M')else np.nan
    return (rain,float(p>0.)if p>=0 else np.nan,p if p>=0 else np.nan,wet,t-dp,t,
            number(r['sknt']),number(r['mslp']),number(r['vsby']),covered,frozen)


@lru_cache(12)
def station(name):
    path=source(name)
    receipt=read(path.with_suffix('').with_suffix('.json'))
    url=urllib.parse.urlsplit(receipt['url'])
    args=urllib.parse.parse_qs(url.query)
    assert url.hostname=='mesonet.agron.iastate.edu'and args['tz']==['Etc/UTC']
    assert args['station']==[name[1:]]and args['report_type']==['3']and sha(path)==receipt['sha256']
    rows={}
    with gzip.open(path,'rt')as f:
        for r in csv.DictReader(f):
            assert r['station']==name[1:]
            ts=int(datetime.fromisoformat(r['valid']).replace(tzinfo=timezone.utc).timestamp())
            if ts in rows:rows[ts]=None
            else:rows[ts]=decode(r)
    ticks=sorted(k for k,v in rows.items()if v is not None)
    return ticks,rows,receipt['url']


def summaries(samples):
    a=np.array(samples,float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        rain,wet,p,trace,spread,temp,wind,press,vis,over,freeze=np.nanmean(a,axis=0)
        hi=np.nanmax(a[:,2]);lo=np.nanmin(a[:,4])
        return np.array([len(a),rain,wet,p,hi,trace,spread,lo,temp,wind,press,vis,over,freeze])


def live(name,cut):
    dates,x,url=station(name)
    j=bisect_right(dates,cut-DELAY-1)-1
    if j<1 or cut-dates[j]>MAXAGE:return
    at=dates[j]
    target=at-3*3600
    k=bisect_right(dates,target+TOLERANCE)-1
    if k<0 or abs(dates[k]-target)>TOLERANCE:return
    return (at,x[at],dates[k],x[dates[k]],url)


@lru_cache(3300)
def air(region,cut):
    records={site:v for site in GROUPS[region]if site in SITES and (v:=live(site,cut))}
    if not records:return
    newest=max(v[0]for v in records.values())
    assert newest+DELAY<cut
    current=summaries([v[1]for v in records.values()])
    previous=summaries([v[3]for v in records.values()])
    x=np.r_[current,current-previous]
    title=REGIONS[region]+' hourly surface observations: rain codes, amounts, pressure and changes'
    labels={key:[v[0],v[2],v[4]]for key,v in records.items()}
    intro=('Observed at '+', '.join(s+' '+stamp(v[0])for s,v in records.items())+'. '
       'IEM ASOS reports. Change vs same sites about 3 hours earlier. '
       'No code counts as no mention. Trace only in wet fraction. ')
    text=intro+'. '.join(k+': '+short(v)for k,v in zip(HEADER,x))+'.'
    item=listing(AGENCY,'echo',title,text,newest+DELAY,next(iter(records.values()))[4],HEADER,x,REPORT,region)
    item.pop('uid')
    item.update(references=labels)
    return dict(item,uid=digest(item))


def rates(clocks):
    def target(name,year):return PACK/'minute'/f'{name}_{year}.zip'
    def checked(name,year):
        path=target(name,year)
        r=read(path.with_suffix('.json'))
        assert r['sha256']==sha(path)and r['clock']=='EST (UTC-5 year round)'
        assert r['key']==f'DAT_ASCII_{PRICE}_M1_{year}.csv'
        return dict(r,status='ok')
    with patch.object(value_marketwire,'check',checked),patch.object(value_marketwire,'target',target):
        x,times=value_marketwire.quotes(PRICE,clocks-HOLD)
    records={}
    for cut,when,values in zip(clocks,times,x,strict=True):
        if not when:continue
        assert 0<when<cut
        h='US dollar against Japanese yen. Intraday exchange rate movements and sharp price changes'
        body=('USD JPY exchange rate quote through '+stamp(when)+'. Historical bid log returns in percent. '
              'Range and realized volatility over the past twelve hours. '+
              '. '.join(k+': '+short(v)for k,v in zip(FIELDS,values))+'.')
        url='https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/USDJPY'
        records[int(cut)]=listing(ISSUER,'quotes',h,body,when,url,FIELDS,values,PRICE)
    return records


def build():
    tic=monotonic()
    cfg=settings()
    if LOCK.exists():
        assert read(LOCK)['spec']==cfg and read(LOCK)['data']==sha(ACTIVE)
        return
    assert not (OUT/'frozen.json').exists()
    db=database()
    assert len(SITES)>0
    currencies=rates(np.array(sorted({r['cut'] for r in db['views'].values()})))
    payload={};coverage=defaultdict(Counter);database_=dict()
    for uid,r in db['views'].items():
        cut=r['cut']
        now=[currencies.get(cut)]
        for region in sorted(set(locations(r['task']))&set(REGIONS)):now.append(air(region,cut))
        eligible={};previous=limit(r)
        for d in now:
            if not d or d['ts']<previous:continue
            assert previous<=d['ts']<cut and d['content']==signature(d['body'])
            fields=literal(d)
            key=d['uid']
            assert d==database_.setdefault(key,d)
            eligible[key]=fields
            coverage[r['task'],r['part']][d['channel']]+=1
        payload[uid]=eligible
    counts=Counter(d['channel']for d in database_.values())
    data_=dict(docs=database_,items={k:list(v)for k,v in payload.items()})
    save(ACTIVE,gzip.compress(json.dumps(data_,sort_keys=True,allow_nan=False).encode(),mtime=0))
    rows=[dict(task=t,stage=p,subject=kind,count=n)for(t,p),v in coverage.items()for kind,n in v.items()]
    print(utc(),dict(counts),len(payload),'origins')
    publish(LOCK,dict(spec=cfg,data=sha(ACTIVE),coverage=table(STORE/'coverage.csv',rows),
         counts=dict(counts),seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def additions():
    f=read(LOCK)
    assert f['spec']==settings() and f['data']==sha(ACTIVE)
    return json.loads(gzip.decompress(ACTIVE.read_bytes()))


def materials():
    for d in additions()['docs'].values():yield vector_text(d,0)


def embed(physical):
    info=dict(parent=sha(INDEX),current=sha(LOCK),seed=SEED)
    with storage():vi.ingest(TAG,materials(),physical,info)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=('build','embed'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.action=='build':build()
    else:embed(a.physical)
