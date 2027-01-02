"""Dated answers to measurement requests. No candidate can replace the requested asset or weather quantity."""
from value_localnotice import (SEED,SEEDS,TASKS,OUT,CACHE,SETUP,DAY,AIR,H,FMT,UTC,ADDRESS,date,datetime,
    timedelta,ArgumentParser,sha,sha256,read,Path,publish,digest,utc,table,save,np,data,lru_cache,Counter,
    defaultdict,requests,io,re,zipfile,monotonic,sleep,SITES,REGIONS,locations,QUANT,PRODUCTS,CACHE_,
    ARCHIVE,OUTPUT,MARK,BEFORE,MINUTE,file,validated,raw,
    LAG,Issue,seconds,clean,issue,late,receipt,verify,records,
    GROUPS,SIGNED,LEVELS,geography,matrix,save_npz,
    district,stations,signals,ticket,CHECK,EXTRA)
from value_dailyclimate import (PRODUCT as DAILY,keys as groups,catalogue as statements,choose as issued,
    SUMMARY as CLIMATE,EFFECTS)
from value_nearby import station,SITES as ASOS,DELAY as STATION_DELAY,source as sourcefile,MAXAGE
from value_fundindex import (archive as bars,ASSETS,FUNDS,VERSION as USSTAMP,MINUTE,LAG as US_LAG,
          HORIZON,values as field)
from value_sgxsession import (sessions,match as trade,features as describe,SUMMARY as SGSSTAMP,PRODUCT as FUTURE)
from value_entrant import STAMP,informative
from value_assimilate import state
from value_pricedesk import EARLY,TRAIN,CLOSE,PHASES
import value_dailyclimate,value_nearby,value_fundindex,value_sgxsession,value_localnotice

OFFERS=OUTPUT/'measurements'
ABOUT=OFFERS/'registry.json'
TURN=(EARLY,TRAIN,*PHASES)
LAGS=(0,EXTRA)
ISSUED='outlook'
OBSERVED='observed'
TAG='commentary'
ASSET='tape'
DERIVATIVE='futures'
SCALE=('0.01','0.25','0.50','1.00','1.50')
UNIT=('threshold reached','distance km','signed log distance km')
COLUMNS=[v+' inch '+k for v in SCALE for k in UNIT]
OBS_COLUMNS=('24 report accumulation lower bound inches','peak hourly precipitation inches',
   'wet hours incl trace','rain or drizzle hours','last three reports lower bound inches',
   'latest observed lower bound inches','first-to-last report pressure tendency mb','latest dew point depression F')
FUNDCOL=('log return percent','realized volatility percent','log volume','change versus weighted average percent',
          'correlation of minute volume and log return','log volume ratio last half over first','return acceleration')
FUTURECOL=('settlement log change','session log return','session log range','volume log change',
            'open interest log change','log close relative to settlement')
FUNDLENGTH=60
HISTORY=24


def header(key,kind,name,description,cols):
    return dict(key=key,kind=kind,instrument=name,description=description,columns=list(cols))


def supplied(t):
    # Apply clock/coverage checks on the early period only. Observations are still unknown to the caller.
    if t not in informative():return []
    records=[];city=district(t)
    if city:
        labels=geography()[0]
        for j in stations(city):
            who=labels[j]
            records.append(header('wpc_'+who,ISSUED,who,'WPC 24 hour quantitative precipitation forecast '
               'discussion. Latest printed water equivalent contours and distance. Covers '+city+' at '+who+
               '. All precipitation types. No station observations.',COLUMNS))
        for k in DAILY:
            rows=statements(k)
            for subject,ix in groups(rows).items():
                place={REGIONS.get('NWS/'+rows[i]['agency'][1:])for i in ix}
                if place!={city}:continue
                if min(rows[i]['available']for i in ix)>=min(state(t,EARLY)['times']):continue
                records.append(header(k+'_'+subject,TAG,subject,k+' NWS '+city+' '+subject+
                     ' local climate report. Precipitation and rain intensity over the printed local day or part '
                     'thereof. Not a rolling day.',EFFECTS))
        for region in sorted(locations(t)):
            for code in GROUPS.get(region,()):
                if code in ASOS:
                    records.append(header('asos_'+code,OBSERVED,code,'ASOS '+city+' '+code+
                      ' observations ending before cutoff. Trailing 24 consecutive hourly precipitation reports, '
                      'trace, rain codes, pressure trend and current dew point depression.',OBS_COLUMNS))
    if np.isin(state(t,EARLY)['times'],exchange()['times']).all():
        for symbol in ASSETS:
            records.append(header('us_'+symbol,ASSET,symbol,symbol+' '+FUNDS[symbol]+
              f'. Last {FUNDLENGTH} minute price action, volume and momentum divergence, window ends '
              f'{HORIZON} minutes before US close. Not cash index volume.',FUNDCOL))
        records.append(header('sgx_nk',DERIVATIVE,'SGX NK',FUTURE+
                 ' latest two released daily sessions, price, range, volume and open interest changes. '
                 'Not hourly, not cash index quotes.',FUTURECOL))
    return records


def require():
    return dict(script=sha(Path(__file__)),clock=sha(SETUP),entrants=sha(STAMP),
            maps=sha(CHECK),daily=sha(CLIMATE),supply=sha(USSTAMP),settlements=sha(SGSSTAMP),
            episodes=[sha(sourcefile(k).with_suffix('').with_suffix('.json'))for k in ASOS],
            code=[sha(Path(v.__file__))for v in (value_localnotice,value_dailyclimate,value_nearby,
                 value_fundindex,value_sgxsession)],seed=SEED,seeds=list(SEEDS),delays=list(LAGS))


@lru_cache(1)
def offer():
    d=read(ABOUT)
    assert d['config']==require()and d['hash']==digest(d['catalog'])
    return d['catalog']


def create():
    tic=monotonic()
    if ABOUT.exists():offer();return
    rows={t:supplied(t)for t in TASKS}
    for h in rows.values():
        assert len(h)==len(set(r['key']for r in h))
    publish(ABOUT,dict(config=require(),catalog=rows,hash=digest(rows),utc=utc(),seconds=monotonic()-tic))
    print(utc(),{t:len(ls)for t,ls in rows.items()},flush=True)


def weather_record(code,cuts,lag):
    stamps,rows,url=station(code)
    ts=np.array(stamps);m=np.searchsorted(ts,cuts-lag-STATION_DELAY,'left')-1
    positions=m[:,None]-np.arange(HISTORY-1,-1,-1)
    ok=(m>=HISTORY-1)&(cuts-lag-ts[m]<=MAXAGE)
    valid=np.all(np.diff(ts[positions]//H,axis=1)==1,axis=1)
    ok&=valid
    body=np.array([rows[j]for j in stamps])
    v=body[positions]
    p=v[:,:,2];wet=v[:,:,3]
    # A trace with no numeric amount contributes a zero lower bound and a positive wet hour.
    rain=np.where((wet==1.)&~np.isfinite(p),0.,p)
    x=np.column_stack([rain.sum(-1),rain.max(-1),wet.sum(-1),v[:,:,0].sum(-1),rain[:,-3:].sum(-1),
                      rain[:,-1],v[:,-1,7]-v[:,0,7],v[:,-1,4]])
    assert np.all(ts[m[ok]]+STATION_DELAY+lag<cuts[ok])
    return np.where(ok[:,None],x,np.nan),np.where(ok,ts[m]+STATION_DELAY,0),np.where(ok,m,-1)


@lru_cache(1)
def exchange():return bars()


def session_stats(bars,valid):
    # Equal window and completeness checks for every named instrument.
    complete=np.all(valid,axis=1)
    o,h,l,c,v=bars.transpose(2,0,1)
    ok=np.isfinite(o+c+v)&(o>0.)&(c>0.)&(v>=0.)
    complete&=(ok.sum(1)*2>=bars.shape[1])
    complete&=ok[:,:5].any(1)&ok[:,-5:].any(1)
    def measure(k):return field(bars,valid,k)[0]
    dv=np.where(ok,v,0.);dx=np.where(ok,np.log(c/o),0.)
    def center(a):return np.where(ok,a-a.sum(1,keepdims=True)/np.maximum(1.,ok.sum(1,keepdims=True)),0.)
    a,b=center(dx),center(np.log1p(dv))
    var=np.sqrt((a*a).sum(1)*(b*b).sum(1))
    corr=np.divide((a*b).sum(1),var,out=np.full_like(var,np.nan),where=var>0.)
    mid=bars.shape[1]//2
    total=np.log1p(dv.sum(1))
    change=np.log1p(dv[:,mid:].sum(1))-np.log1p(dv[:,:mid].sum(1))
    acceleration=dx[:,mid:].sum(1)-dx[:,:mid].sum(1)
    x=np.column_stack([measure('return'),measure('volatility'),total,measure('finish'),corr,change,acceleration])
    return np.where(complete[:,None],x,np.nan)


@lru_cache(26)
def trades(symbol,lag):
    book=exchange();s=lag//MINUTE
    idx=slice(-s-FUNDLENGTH,-s or None)
    x=book['x'][ASSETS.index(symbol),:,idx]
    valid=book['ok'][:,idx]
    y=session_stats(x,valid)
    stamps=book['stamp'][:,idx][:,-1]+US_LAG
    assert np.all(stamps+lag<book['times'])
    return y,stamps


@lru_cache(1)
def prices():return sessions()


def sgx(cuts,lag):
    values=np.full((len(cuts),len(FUTURECOL)),np.nan)
    posted=np.zeros(len(cuts),int);index=np.full(len(cuts),-1,int)
    for i,c in enumerate(cuts):
        r=trade(prices(),int(c),lag)
        if r is None:continue
        v=describe(r,c)
        values[i]=np.concatenate([v[key]for key in ('return','trading','positions','premium')])
        posted[i]=r['time']-lag;index[i]=r['last']
    return values,posted,index


def lookup(t,request,z,lag):
    assert lag in LAGS
    k=request['kind'];key=request['key'];code=request['instrument'];cut=z['times']
    if k==ISSUED:
        city=district(t)
        q=ticket(t,z['ix'],lag)[:,0]
        j=geography()[0].index(code)
        assert geography()[1][j]==city
        rows,d=matrix()
        h=q>=0
        at=np.array([rows[i]['available']if i>=0 else 0 for i in q])
        y=signals(city,q)[:,stations(city).index(j)].reshape(len(q),-1)
        assert all((not good)or rows[i]['start']==a and rows[i]['end']==b for good,i,a,b in
                   zip(h,q,z['start'],z['end'],strict=True))
        return y,at,q
    if k==TAG:
        source=statements(key.split('_')[0]);ix=groups(source)[code]
        q=issued(source,ix,cut,lag)
        at=np.array([source[i]['available']if i>=0 else 0 for i in q])
        return np.array([source[i]['values']if i>=0 else [np.nan]*len(EFFECTS)for i in q],float),at,q
    if k==OBSERVED:return weather_record(code,cut,lag)
    if k==DERIVATIVE:return sgx(cut,lag)
    if k==ASSET:
        x,stamp=trades(code,lag)
        ts=exchange()['times'];j=np.searchsorted(ts,cut)
        np.testing.assert_array_equal(ts[j],cut)
        y=x[j];valid=np.isfinite(y).any(1)
        return y,np.where(valid,stamp[j],0),np.where(valid,j,-1)
    raise KeyError(k)


def path(t,s,lag):return OFFERS/s/str(lag)/(t+'.json')


def mark(s,lag):return path(TASKS[0],s,lag).parent/'complete.json'


def spec(s,lag):return dict(stage=s,lag=lag,source=sha(ABOUT),code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS))


def snapshot(t,s,lag):
    z=state(t,s);cols=offer()[t]
    values=[];positions=[];available=[];offset=[0]
    observations=[]
    for r in cols:
        y,at,idx=lookup(t,r,z,lag)
        assert y.shape==(len(z['ix']),len(r['columns']))
        assert np.all(np.isfinite(y)|np.isnan(y))
        hit=np.isfinite(y).any(1)
        assert np.all(at[hit]>0)and np.all(at[hit]+lag<z['times'][hit])
        assert np.all(idx[hit]>=0)
        values.append(y);positions.append(idx);available.append(at);offset.append(offset[-1]+y.shape[1])
        observations.append(dict(task=t,key=r['key'],kind=r['kind'],n=len(hit),hits=int(hit.sum())))
    def cols_(rows,dtype):return np.column_stack(rows)if rows else np.empty((len(z['ix']),0),dtype)
    result=dict(x=cols_(values,float),source=cols_(positions,int),available=cols_(available,int),
              offset=np.array(offset),ids=z['ids'],ix=z['ix'],times=z['times'])
    return result,observations


def materialize(s,lag):
    tic=monotonic();create()
    f=mark(s,lag);cfg=spec(s,lag)
    if f.exists():validate(s,lag);return
    files={};rows=[]
    for t in TASKS:
        p=path(t,s,lag);a=p.with_suffix('.npz')
        if not p.exists():
            values,counts=snapshot(t,s,lag)
            if a.exists():
                with np.load(a,allow_pickle=False)as q:
                    for k,u in values.items():np.testing.assert_array_equal(u,q[k])
            else:save_npz(a,**values)
            publish(p,dict(spec=cfg,file=sha(a),observations=counts))
        m=read(p);assert m['spec']==cfg and m['file']==sha(a)
        files[t]=sha(p);rows+=m['observations']
        print(utc(),s,t,len(m['observations']),round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=cfg,files=files,summary=table(f.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))


@lru_cache(8)
def validate(s,lag):
    f=mark(s,lag)
    m=read(f)
    assert m['spec']==spec(s,lag)and m['summary']==sha(f.with_suffix('.csv'))
    return m


@lru_cache(56)
def responses(t,s,lag=0):
    p=path(t,s,lag);f=p.with_suffix('.npz')
    assert validate(s,lag)['files'][t]==sha(p)and read(p)['file']==sha(f)
    with np.load(f,allow_pickle=False)as q:return dict(q)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(*TURN,'inventory'))
    p.add_argument('--lag',type=int,choices=LAGS,default=0)
    a=p.parse_args()
    if a.stage=='inventory':create()
    else:materialize(a.stage,a.lag)
