"""Decision-time evidence with literal return values and distinct coverage, eligibility and age.

Archive adapters have no evaluation labels, model scores, or class-direction rules. The same files
and candidate set are visible to every querying policy, including the statistical alternatives.
"""
from value_pointshelf import (SEED,SEEDS,SETUP,TASKS,np,OUT,CACHE,Path,read,sha,publish,table,utc,
      monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,data,HOUR,BUFFER,DELAY,GUIDE,
      SCALE,KINDS,LEVELS,amount,spec as point_spec,INDEX as POINT,catalog,verified,save,PIL)
from value_verticals import (MINUTE,GAP,LAG,HORIZON,RADIUS,NOTE as SPREAD,SHIFTS,
              catalogue as vertical_index,read_page,audit)
from value_mosaic import SITES,REGIONS
from value_archive import locations
from datetime import datetime,timezone
import value_pointshelf,value_verticals,value_mosaic,value_archive
import json,gzip

ROOT=OUT/'threshold_records'
STORAGE=CACHE/'threshold_records'
NOTE=ROOT/'data.json'
BUFFERING=(0,DELAY)
WINDOW=30
POINTS='station'
VERTICAL='vertical'
SKY=('Rain or showers','Thunderstorms','Drizzle or sprinkles','Snow ice or freezing precipitation')
GROUPS=(('RAIN','RAIN SHWRS'),('TSTMS',),('DRIZZLE','SPRINKLES'),
        tuple(k for k in KINDS if k not in ('RAIN','RAIN SHWRS','TSTMS','DRIZZLE','SPRINKLES')))
OBSERVER={POINTS:('12h probability of measurable precipitation percent','12h amount lower inches',
 '12h amount upper inches','12h amount range width inches','Temperature F','Relative humidity percent',
 *SKY),VERTICAL:('Lower put spread ratio','Upper call spread ratio','Call minus put spread ratio',
 'Call plus put spread ratio','Lower ratio interquartile range','Upper ratio interquartile range',
 'Change in lower ratio','Change in upper ratio')}
REFERENCE={POINTS:'NWS point forecast. Twelve-hour precipitation amount ranges, three-hour snapshot codes.',
 VERTICAL:'SPY ETF option last trades, same expiry and minute. Strike-normalized price differences, not probabilities.'}


def stamp(x):return datetime.fromtimestamp(int(x),timezone.utc).isoformat()


def geometry(site,city):
    u,v=site;a,b=SITES[city]
    return (v-b)*np.cos(np.deg2rad(a))*111.,(u-a)*111.


def snapshots(x):
    # Absent weather codes mean no mention, not a measurement of zero rainfall.
    grades=[]
    for keys in GROUPS:
        codes=[x[key]for key in keys if key in x]
        if any(c not in LEVELS for c in codes):return None
        grades.append(max([LEVELS[c]for c in codes],default=0))
    try:t,r=int(x['TEMP']),int(x['RH'])
    except (ValueError,KeyError):return None
    if not -100<=t<=160 or not 0<=r<=100:return None
    return [t,r,*grades]


def covered(d,lo,hi):
    # No apportionment of an indivisible QPF range. Keep exact overlap and start/end on the receipt.
    days=[];ranges=[]
    for start,stop,a in d['periods']:
        if start>=hi or stop<=lo or not set(SCALE[:2])<=set(a):continue
        assert stop-start==12*HOUR
        pop=amount(a[SCALE[0]])[0]
        lower,upper=amount(a[SCALE[1]])
        days.append([pop,lower,upper,upper-lower])
        ranges.append([int(start),int(stop),int(min(stop,hi)-max(start,lo))])
    visible=[(t,snapshots(v))for t,v in d['points'] if lo<=t<hi]
    events=[(t,v)for t,v in visible if v is not None]
    if not days or not events:return None
    assert all(a[1]<=b[0]for a,b in zip(ranges,ranges[1:]))
    return dict(interval=ranges,ticks=[int(t)for t,v in events],
               groups=[days,[v for t,v in events]])


def summary(visible):
    amounts,points=visible['groups']
    lengths=np.asarray([a[2]for a in visible['interval']],float)
    y=np.stack([np.r_[np.average(amounts,axis=0,weights=lengths),np.mean(points,axis=0)],
                np.r_[np.max(amounts,axis=0),np.max(points,axis=0)]])
    return y.tolist()


def latest(docs,clock,delays):
    assert np.all(np.diff(clock)>0)
    buckets=defaultdict(dict)
    for doc in docs:
        for lag in delays:
            arrival=doc['available']+lag
            i=np.searchsorted(clock,arrival,side='right')
            while i<len(clock)and clock[i]-arrival<=DAY:
                key=(lag,int(clock[i]),doc['station'])
                saved=buckets[key]
                if saved and next(iter(saved.values()))['available']<doc['available']:saved.clear()
                if not saved or next(iter(saved.values()))['available']==doc['available']:
                    saved[doc['hash']]=doc
                i+=1
    return buckets


def point_results(product,clock,windows,log):
    region='NWS/'+product[3:];city=REGIONS[region]
    days=sorted({int(x)for t in TASKS if region in locations(t)for x in clock[t]})
    pending=latest(catalog(product),np.asarray(days),BUFFERING)
    for (delay,cut,name),items in sorted(pending.items()):
        if len(items)!=1:log['ambiguous']+=1;continue
        d=next(iter(items.values()));at=d['available']+delay
        assert cut-DAY<=at<cut and d['product']==product
        dx,dy=geometry(d['location'],city)
        for start,end in sorted(windows[cut]):
            record=covered(d,start,end)
            if record is None:log['no_overlap_or_invalid']+=1;continue
            detail=summary(record)
            cover=sum(v[2]for v in record['interval'])/(end-start)
            inside=sum(v[2]==12*HOUR for v in record['interval'])
            side=dict(overlap=cover,full=inside,points=len(record['ticks']),dx=float(dx),dy=float(dy))
            assert 0.<cover<=1. and np.shape(detail)==(2,len(OBSERVER[POINTS]))
            info=dict(kind=POINTS,region=region,product=product,name=name,unit=product+' '+name,
                title=city+' region, '+name+' NWS forecast: precipitation probability, amount, type and humidity.',
                cut=cut,start=start,end=end,lag=delay,at=at,source=d['url'],position=d['location'],
                uid=d['hash'],raw=d['raw'],body=d['body'],fields=side,x=detail,
                coverage=record['interval'],snapshots=record['ticks'])
            log['records']+=1
            yield info


def paired(raw,radius,cut,lag):
    assert lag in BUFFERING
    stop=cut-HORIZON*MINUTE-lag
    good=(raw['stamp']>=stop-WINDOW*MINUTE)&(raw['stamp']<stop)&(raw['edge']==radius)
    x=np.flatnonzero(good)
    k=x[:-1];q=x[1:]
    ok=(raw['expiry'][k]==raw['expiry'][q])&(raw['stamp'][k]==raw['stamp'][q])
    k,q=k[ok],q[ok]
    assert np.all(~raw['call'][k])and raw['call'][q].all()
    assert np.array_equal(raw['anchor'][k],raw['anchor'][q])
    if not len(k):return
    for expiry in sorted(set(raw['expiry'][k])):
        same=raw['expiry'][k]==expiry
        left,right=k[same],q[same]
        if len(left)<2 or raw['stamp'][left[-1]]<stop-GAP*MINUTE:continue
        t=raw['stamp'][left]
        assert np.all(np.diff(t)>0)and t[-1]+LAG+lag<cut
        ratio=np.column_stack((raw['slope'][left],raw['slope'][right]))
        delta=ratio[-1]-ratio[0]
        dev=np.diff(np.quantile(ratio,[.25,.75],axis=0),axis=0)[0]
        def row(r):
            return np.r_[r,r[1]-r[0],r.sum(),dev,delta].tolist()
        x=[row(np.median(ratio,axis=0)),row(ratio[-1])]
        title='SPY ETF vertical spread at +/-'+('%g'%(radius*100.))+'% of contemporaneous underlying price'
        desc=title+', put and call ratios at expiration '+str(np.datetime64(int(expiry),'D'))+'. '
        desc+='Last '+str(len(left))+' paired minutes. Median then last put/call. '
        desc+=' '.join('%.6f %.6f.'%tuple(r[:2])for r in x)
        body=dict(product=title,kind=VERTICAL,region='',unit=title,title=title,name=title,x=x,
            cut=int(cut),at=int(t[-1]+LAG+lag),lag=lag,source='SPY',expiration=int(expiry),body=desc,
            fields=dict(tenor=int(expiry-cut//DAY),points=len(left),radius=radius),
            uid=digest([title,int(cut),int(expiry),left.tolist(),right.tolist()]),legs=[left.tolist(),right.tolist()])
        if not 0<body['fields']['tenor']<=8:raise ValueError('invalid traded horizon')
        yield body


def financial():
    meta=vertical_index()
    for i,c in enumerate(meta['clock']):
        raw=read_page(i,meta['files']);audit(raw,c)
        for lag in BUFFERING:
            for r in RADIUS:
                # First valid expiry, with the same observations on both sides. Never use the future payoff.
                d=next(paired(raw,r,c,lag),None)
                if d is not None:yield d|dict(page=i)


def path(k):return STORAGE/(k+'.json.gz')


def address(k):return ROOT/(k+'.json')


def config():
    return dict(program=sha(Path(__file__)),seeds=list(SEEDS),seed=SEED,forecast=sha(POINT),bars=sha(SPREAD),
       inputs=sha(SETUP),window=WINDOW,delays=list(BUFFERING),fields={k:list(x)for k,x in OBSERVER.items()},
       linked=[sha(Path(m.__file__))for m in (value_pointshelf,value_verticals,value_mosaic,value_archive)])


def write(name,stream,cfg,log):
    meta=address(name);store=path(name)
    if not meta.exists():
        records=list(stream)
        assert all(a['at']<a['cut']and np.isfinite(a['x']).all()for a in records)
        save(store,gzip.compress(json.dumps(records,sort_keys=True,allow_nan=False).encode(),mtime=0,compresslevel=4))
        counts=Counter(q['unit']for q in records)
        publish(meta,dict(signature=cfg,archive=sha(store),n=len(records),units=dict(counts),stats=dict(log)))
    m=read(meta)
    assert m['signature']==cfg and m['archive']==sha(store)
    return dict(channel=name,records=m['n'],units=len(m['units']),mark=sha(meta))


def run():
    start=monotonic();cfg=config();tag=digest(cfg);receipts=[]
    if NOTE.exists():manifest();return
    clock={};windows=defaultdict(set)
    for t in TASKS:
        d=data(t);clock[t]=d['times'][d['source']!='support']
        for w,a,b in zip(d['times'],d['start'],d['end']):
            windows[int(w)].add((int(a),int(b)))
    for product in sorted(set(PIL.values())):
        log=Counter();item=write(product,point_results(product,clock,windows,log),tag,log)
        receipts.append(item);print(utc(),item,round(monotonic()-start,1),flush=True)
    item=write(VERTICAL,financial(),tag,{})
    receipts.append(item);print(utc(),item,round(monotonic()-start,1),flush=True)
    publish(NOTE,dict(spec=cfg,receipts=receipts,report=table(NOTE.with_suffix('.csv'),receipts),
               seconds=monotonic()-start,utc=utc()))


@lru_cache(1)
def manifest():
    m=read(NOTE)
    assert m['spec']==config() and m['report']==sha(NOTE.with_suffix('.csv'))
    return m


@lru_cache(4)
def packet(k):
    r=next(x for x in manifest()['receipts'] if x['channel']==k)
    p=address(k);local=path(k)
    assert r['mark']==sha(p)and read(p)['archive']==sha(local)
    return json.loads(gzip.decompress(local.read_bytes()))


if __name__=='__main__':ArgumentParser().parse_args();run()
