"""Extend a timestamped shelf in response to actual free queries, keeping proxies and observations distinct."""
from value_unmet import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,ArgumentParser,
    write_file,digest,lru_cache,DAY,INDEX,COLUMNS,stack,arrange,DATA,DEPOT,SEAL,Counter,echo)
from value_contact import memory,base,independent,LOW,SUPPORT
from value_twinask import MAIN,SIGN
from datetime import datetime,date,timedelta
import value_unmet as old
import value_bondlog as bond
import value_japanrelease as publication
import value_dates as plans
import value_corridor as corridor
import value_weathercodes as surface
import value_contact,value_pricewire

FOLDER=DEPOT/'requests'
LIBRARY=DATA/'requests'
CATALOG=FOLDER/'library.json'
RATE='curve'
INFLATION='publication'
AGENDA='calendar'
NETWORK='network'
KNOT=1.852
FACTS=('station wind convergence per hour','station vapor pressure flux convergence proxy hPa per hour',
       'station vapor pressure advection proxy hPa per hour','station mean vapor pressure hPa')
INTEREST=('yield2','yield10','long_short')
LABELS=('two year yield','ten year yield','ten minus two year spread')
ISSUERS=('US Treasury','Japan Ministry of Finance')


def interpolate(points,temp,spread,u,v):
    """Estimate first derivatives of local planes, not motion of a particular storm."""
    a=np.column_stack((np.ones(len(u)),points))
    if len(a)<a.shape[1]+1 or np.linalg.matrix_rank(a)<a.shape[1]:return None
    dew=temp-spread
    assert np.isfinite(np.r_[temp,spread,u,v]).all()and np.all(dew>-243.5)
    pressure=6.112*np.exp(17.67*dew/(dew+243.5))
    winds=np.column_stack((u,v))*KNOT
    xx=np.column_stack((winds,winds*pressure[:,None],pressure))
    b=np.linalg.lstsq(a,xx,rcond=None)[0]
    advection=-winds.mean(0)@b[1:,4]
    return np.array([-b[1,0]-b[2,1],-b[1,2]-b[2,3],advection,pressure.mean()])


def network(t,d):
    for code in sorted(set(echo.REGIONS)&set(echo.locations(t))):
        place=echo.REGIONS[code];items=corridor.sites()[place]
        coords={f"OBS_K{v['code']}":v for v in items}
        fields=[surface.FIELDS[j]for j in (9,10,14,15)]
        n=len(d['time'])
        lookup={(k,f):j for j,(k,f)in enumerate(zip(d['key'],d['field']))if k in coords}
        stations=sorted(set(k for k,f in lookup))
        assert stations
        layout=np.array([[lookup[k,f]for f in fields]for k in stations])
        radius=np.array([coords[k]['range_km']for k in stations])
        angle=np.deg2rad([coords[k]['bearing']for k in stations])
        position=np.column_stack((radius*np.sin(angle),radius*np.cos(angle)))
        x=np.full((n,len(FACTS)),np.nan)
        when=np.zeros(n,int);count=when.copy();row=when.copy()
        for i,clock in enumerate(d['time']):
            a=d['x'][i,layout]
            valid=np.isfinite(a).all(1)
            index=layout[valid]
            if not len(index):continue
            for key in ('row','when','bill'):
                u=d[key][i,index]
                assert np.all(u==u[:,:1])
            stamp=d['when'][i,index[:,0]]
            assert np.all((stamp>=clock-surface.HOUR)&(stamp<clock))
            measurements=interpolate(position[valid],*a[valid].T)
            if measurements is None:continue
            x[i]=measurements;row[i]=i+1;when[i]=stamp.max();count[i]=d['bill'][i,index[:,0]].sum()
        yield arrange('stations_'+place,place+' recent surface station network',
           'low level wind and moisture proxies assembled from original surface bulletins',NETWORK,
           FACTS,x,row,0,when,count)


def rates(times):
    for code,issuer in zip(bond.CODES[:2],ISSUERS):
        rows=sorted((r for r in bond.records('retrospective')if r['code']==code),key=lambda r:r['ts'])
        if times.max()<=rows[0]['ts']:continue
        n=len(times);stamp=np.array([r['ts']for r in rows])
        assert np.all(np.diff(stamp)>0)
        x=np.full((n,len(INTEREST)*3),np.nan)
        row=np.zeros_like(x,int);when=row.copy();other=row.copy()
        names=[]
        for lag in (0,1,5):
            for field in LABELS:
                names.append(field+(f' change over {lag} published intervals'if lag else ' percent'))
        for i,k in enumerate(np.searchsorted(stamp,times)-1):
            if k<0 or times[i]-stamp[k]>bond.MAX_LAG:continue
            for b,lag in enumerate((0,1,5)):
                if k<lag:continue
                for j,field in enumerate(INTEREST):
                    label=field+(f'_change_{lag}'if lag else '')
                    v=rows[k]['measure'][label]
                    if lag:
                        a=rows[k]['measure'][field]-rows[k-lag]['measure'][field]
                        assert abs(v-a)<1.e-9
                    col=b*len(INTEREST)+j
                    x[i,col]=v;row[i,col]=k+1;when[i,col]=stamp[k]
                    if lag:other[i,col]=k+1-lag
        yield arrange('rates_'+issuer,issuer+' archived government bond yield series',
            'delayed government bond yield curve and changes in percentage points',RATE+'_'+code,
            names,x,row,other,when,1+(other>0))


def japan(times):
    rows=publication.records()
    stamp=np.array([v['available']for v in rows])
    if times.max()<=stamp[0]:return
    x=np.full((len(times),3),np.nan)
    when=np.zeros(len(times),int);row=when.copy()
    for i,k in enumerate(np.searchsorted(stamp,times)-1):
        if k<0 or times[i]-stamp[k]>value_pricewire.LIMIT:continue
        x[i]=[rows[k]['numbers'][key]for key in publication.KEYS]
        row[i]=k+1;when[i]=stamp[k]
    fields=('national CPI twelve month inflation percent','core CPI excluding fresh food twelve month change percent',
            'CPI excluding fresh food and energy twelve month change percent')
    yield arrange('national_cpi','Statistics Bureau of Japan consumer price index official monthly bulletin',
         'Japan national consumer price growth against a year ago',INFLATION,fields,x,row,0,when,1)


def next_planned(cut,calendar):
    now=datetime.fromtimestamp(int(cut),plans.ZONE).date()
    for y in (now.year,now.year+1):
        if y not in calendar or calendar[y]['posted']>=cut:return None
        for entry in calendar[y]['plans']['Consumer Price Index']['dates']:
            day=date.fromisoformat(entry)
            if day>now:return (day-now).days,day,calendar[y]['posted']


def scheduled(times):
    calendar=plans.bank()
    x=np.full((len(times),1),np.nan)
    row=np.zeros(len(times),int);when=row.copy()
    for i,cut in enumerate(times):
        item=next_planned(cut,calendar)
        if not item:continue
        days,future,posted=item
        x[i,0]=days
        # One annual document, even when the countdown changes. Never count it as many independent surprises.
        row[i]=future.year;when[i]=posted
    if not row.any():return
    yield arrange('planned_cpi','US Office of Management and Budget original annual calendar',
         'announced US CPI schedule, without later date changes',AGENDA,
         ('calendar days until next scheduled US consumer price index release',),x,row,0,when,1)


def observations(t):
    past=old.archive(t);times=past['time']
    parts=[*network(t,past),*rates(times),*japan(times),*scheduled(times)]
    if not parts:return None
    return stack(times,parts)


def config():
    return dict(seed=SEED,seeds=list(SEEDS),code=sha(Path(__file__)),supplement=sha(SEAL),
          ids=[sha(p)for p in (MAIN,SIGN,SUPPORT,publication.SUMMARY,bond.name('retrospective'),plans.MANIFEST,
                                    corridor.STATIONS,surface.DONE)],
          sources=[sha(Path(m.__file__))for m in (old,bond,plans,publication,surface,corridor,
                                    value_contact,value_pricewire)],minimum=LOW,knots=KNOT)


def path(t):return LIBRARY/(t+'.npz')


def support(t,b):
    if t not in base.eligible():return np.zeros((2,len(b['field'])),int)
    profile=memory(t)
    index=profile['idx']
    return np.stack([independent(b,index[s])for s in profile['segments']])


@lru_cache(1)
def expand():
    tic=monotonic();cfg=config()
    if not CATALOG.exists():
        assert not (OUT/'frozen.json').exists()
        files={};entries=[]
        for t in TASKS:
            f=FOLDER/(t+'.json')
            if not f.exists():
                b=observations(t)
                if b is None:raise AssertionError(t)
                counts=support(t,b)
                b['counts']=counts
                table_=[]
                for j,field in enumerate(b['field']):
                    ids=b['row'][:,j]
                    ok=ids>0
                    assert np.all(b['when'][ok,j]<b['time'][ok])
                    table_.append(dict(task=t,source=str(b['origin'][j]),column=j,question=str(field),kind=str(b['kind'][j]),
                       n=int(ok.sum()),records=int(np.unique(ids[ok]).size),first=int(counts[0,j]),second=int(counts[1,j]),
                       eligible=bool(counts[:,j].min()>=LOW),buffer=int((b['time'][ok]-b['when'][ok,j]).min())))
                write_file(path(t),b)
                publish(f,dict(entries=table_,spec=cfg,file=sha(path(t))))
            g=read(f);assert cfg==g['spec']and sha(path(t))==g['file']
            files[t]=sha(f);entries+=g['entries']
            print(utc(),t,Counter(v['kind']for v in g['entries']if v['eligible']),flush=True)
        publish(CATALOG,dict(spec=cfg,entries=table(CATALOG.with_suffix('.csv'),entries),files=files,
              seconds=monotonic()-tic,utc=utc()))
    v=read(CATALOG);assert cfg==v['spec']and sha(CATALOG.with_suffix('.csv'))==v['entries']
    return v


@lru_cache(7)
def new(t):
    v=expand();f=FOLDER/(t+'.json')
    assert sha(f)==v['files'][t]and read(f)['file']==sha(path(t))
    with np.load(path(t),allow_pickle=False)as a:return dict(a)


if __name__=='__main__':
    ArgumentParser().parse_args();print(utc(),expand()['seconds'])
