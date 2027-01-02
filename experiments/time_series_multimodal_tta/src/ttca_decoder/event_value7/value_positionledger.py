"""A weekly public report cannot answer an intraday position or quote request."""
from value_positionfiles import (OUT,CACHE,SEED,SEEDS,TASKS,Path,sha,digest,read,publish,table,utc,monotonic,
       np,lru_cache,ArgumentParser,DAY,Counter,defaultdict,save_npz,datetime,date,timedelta,timezone,UTC,
       ROOM,HOME,BASE,LEDGER,YEARS,decode,file,verify)
import value_positionfiles

NAMES={'13874A':'E-MINI S&P 500 STOCK INDEX','240743':'NIKKEI STOCK AVERAGE YEN DENOM',
       '097741':'JAPANESE YEN','1170E1':'VIX FUTURES','209742':'NASDAQ-100 STOCK INDEX (MINI)',
       '045601':'30-DAY FEDERAL FUNDS','043602':'10-YEAR U.S. TREASURY NOTES'}
FIRST='2019-04-01'
PRIMARY=8
SENSITIVITY=15
LAGS=(PRIMARY,SENSITIVITY)
AGENCY='CFTC Traders in Financial Futures futures only'
METADATA=HOME/'positions.json'
CLASSES=('dealer','asset manager','leveraged money','other reportable')
MEASURES=('log open interest','log change in open interest',
          *(g+' '+k+' / open interest'for g in CLASSES for k in ('net','spread')),
          *(g+' net share change'for g in CLASSES))
NOTES='https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm'
EXCEPTION='https://www.cftc.gov/PressRoom/PressReleases/7864-19'
LIMIT=9*DAY


def read_row(r):
    day=r[2]
    name=r[3]
    if day<FIRST or name not in NAMES:return
    assert r[-1]=='FutOnly'and name==r[-5]
    title,venue=r[0].split(' - ',1)
    assert title.strip()==NAMES[name]
    d=datetime.fromisoformat(day).replace(tzinfo=UTC)
    assert d.strftime('%y%m%d')==r[1]
    at=int(d.timestamp())
    a=[int(x)for x in r[7:24]]
    interest=a[0];assert interest>0 and min(a)>=0
    for k in (1,2):
        # Outright and spread legs sum to the published reportable positions on each side.
        assert sum(a[j+k]+a[j+3]for j in range(0,12,3))==a[12+k]
        assert a[12+k]+a[14+k]==interest
    return dict(date=day,day=at,name=name,venue=venue.strip(),units=r[-6],positions=a,
                delta=int(r[24]),hash=digest(r))


def features(prev,now):
    assert prev['name']==now['name']and prev['venue']==now['venue']
    assert 5*DAY<=now['day']-prev['day']<=LIMIT
    a=prev['positions'];b=now['positions']
    def ratios(v):
        return np.array([z/v[0]for j in range(1,13,3)for z in (v[j]-v[j+1],v[j+2])])
    u=ratios(a);v=ratios(b)
    y=np.r_[np.log(b[0]),np.log(b[0]/a[0]),v,(v-u)[::2]]
    assert len(y)==len(MEASURES)and np.isfinite(y).all()
    return y


def collect():
    verify()
    registers=defaultdict(dict);n=0;drops=Counter()
    for y in YEARS:
        _,_,columns,records=decode(file(y).read_bytes())
        assert columns[2]=='Report_Date_as_YYYY-MM-DD'and columns[24]=='Change_in_Open_Interest_All'
        assert columns[8]=='Dealer_Positions_Long_All'and columns[-1]=='FutOnly_or_Combined'
        for j,r in enumerate(records,2):
            n+=1
            u=read_row(r)
            if u is None:continue
            book=registers[u['name']]
            assert u['day']not in book
            book[u['day']]=u|dict(year=y,line=j)
    groups={}
    for code in NAMES:
        records=[v for _,v in sorted(registers[code].items())]
        group=[]
        for prev,now in zip(records,records[1:]):
            if now['day']-prev['day']>LIMIT:drops['gap']+=1;continue
            if now['positions'][0]-prev['positions'][0]!=now['delta']:
                drops['change_mismatch']+=1;continue
            if now['units']!=prev['units']:drops['contract_units']+=1;continue
            group.append(dict(old=prev,new=now,x=features(prev,now).tolist()))
        if not group:raise ValueError('missing '+code)
        groups[code]=group
    return groups,n,dict(drops)


def config():
    return dict(code=sha(Path(__file__)),books=sha(LEDGER),names=NAMES,units=list(MEASURES),
          first=FIRST,days=list(LAGS),seed=SEED,seeds=list(SEEDS),schedules=[NOTES,EXCEPTION],
          release='assumed availability only, potentially revised histories')


def run():
    if METADATA.exists():load();return
    tic=monotonic();g,n,d=collect()
    rows=[dict(code=k,title=NAMES[k],count=len(v),first=v[0]['new']['date'],last=v[-1]['new']['date'])
                for k,v in g.items()]
    publish(METADATA,dict(spec=config(),original=n,omit=d,groups=g,digest=digest(g),
        summary=table(METADATA.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))
    print(utc(),n,d,{k:len(v)for k,v in g.items()},flush=True)


@lru_cache(1)
def load():
    u=read(METADATA)
    assert u['spec']==config()and u['digest']==digest(u['groups'])and u['summary']==sha(METADATA.with_suffix('.csv'))
    return u['groups']


def align(items,times,delay):
    assert delay in LAGS
    arrivals=np.array([v['new']['day']+delay*DAY for v in items])
    assert (np.diff(arrivals)>0).all()
    p=np.searchsorted(arrivals,times,side='left')-1
    good=(p>=0)&(times-arrivals[p]<=LIMIT)
    j=p[good]
    z=np.full((len(times),len(MEASURES)),np.nan)
    z[good]=np.asarray([v['x']for v in items])[j]
    at=np.where(good,arrivals[p],0)
    assert (at[good]<times[good]).all()
    return z,at,np.where(good,p,-1)


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
