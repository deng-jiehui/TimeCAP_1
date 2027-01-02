"""Pair available station forecasts with outcomes of earlier forecasts. Never read a benchmark label here."""
from value_stationletters import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,CYCLES,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,CALENDAR,STATUS,write_file,
    BULLETINS,COLUMNS,OUTCOMES,OFFSET,SHELF,REGISTER,OBSERVED,REPORTS,districts,codes,end,marker,record)
from value_data import SPEC
import value_stationletters

DESK=ORIGIN/'experience'
HOME=LOCAL/'experience'
WEATHER='station'
DELAY=(0,H)
VALID=3
DEN=4
PCT=('PPO','PCO','POS','POZ','TYP','TMP','DPT','CIG','VIS','WSP')
HEAD=('average hourly precipitation probability','fraction of wet forecast hours',
      'conditional snow probability','conditional freezing precipitation probability',
      'fraction of hourly liquid precipitation type forecasts','air temperature Fahrenheit',
      'dewpoint temperature Fahrenheit','cloud ceiling category','horizontal visibility category',
      'wind speed')
WORDS=('maximum hourly precipitation probability','minimum dewpoint depression',
       'peak liquid precipitation probability','maximum two-hour thunder or lightning probability',
       'maximum six-hour measurable precipitation probability','longest wet sequence in hours',
       'fraction of hours both wet and liquid','minimum cloud ceiling category',
       'minimum visibility category','maximum wind speed')
TEXT=('at least one moderate or heavy rain report','rain at any intensity',
      'rain reported but no moderate or heavy rain reported throughout the interval',
      'at least one thunder report','snow in an observation','a precipitation weather code in an observation')
SITES='Airport and local observing stations. Issued hourly forecasts, paired only with past station reports.'


def stop(calendar):
    return min(int(d['times'][d['stage']=='cal'].min())for d in
               (data(t)for t in TASKS if SPEC[t]['calendar']==calendar))


def days(calendar):
    return np.unique(np.concatenate([data(t)['times']for t in TASKS if SPEC[t]['calendar']==calendar]))


def array_key(name,h):return HOME/f'{name}_{h}.npz'
def file_key(name,h):return DESK/f'{name}_{h}.json'


def pack(ids,entities,descriptions,observables,consequences,about,x,time,when,bill,y,due,extra=None):
    # The public object identifier is an archive receipt, not a label.
    n,m,k=x.shape
    assert len(observables)==k and len(consequences)==y.shape[2]and y.shape[:2]==(n,m)
    assert len(time)==n and len(entities)==len(set(entities))==m==len(descriptions)
    assert ids.shape==bill.shape==when.shape==due.shape==(n,m)
    assert np.all(np.diff(time)>0)and (when>=0).all()and (when<time[:,None]).all()
    has=when>0
    assert (has==(bill>0)).all()and (has==(ids!='')).all()
    assert not np.isinf(x).any()and not np.any(np.isfinite(x[~has]))
    assert not np.any((due>0)&~has)
    assert np.all((due>0)==(y>=0).all(2))and np.all(y[due==0]==-1)
    assert np.isin(y,(-1,0,1)).all()and (due[due>0]>np.broadcast_to(time[:,None],due.shape)[due>0]).all()
    return dict(ids=ids,entities=entities,descriptions=descriptions,observables=observables,
                consequences=consequences,about=about,x=x,time=time,when=when,bill=bill,
                y=y,due=due,**(extra or {}))


def seal(name,calendar,h,cfg,reader):
    t=monotonic()
    path=array_key(name,h);note=file_key(name,h)
    spec=dict(seed=SEED,script=sha(Path(__file__)),source=sha(SETUP),adapter=cfg,tests=list(SEEDS),
             service=name,calendar=calendar,delay=h,stop=stop(calendar))
    if not note.exists():
        assert not (OUT/'frozen.json').exists()
        z=reader(h)
        assert z['due'].max()<stop(calendar) and z['time'].max()<=days(calendar).max()
        assert np.all(np.isin(z['time'],days(calendar)))
        write_file(path,z)
        rows=[]
        for j,name_ in enumerate(z['entities']):
            rows.append(dict(entity=name_,times=len(z['time']),available=int((z['when'][:,j]>0).sum()),
                 settled=int((z['due'][:,j]>0).sum()),**{'event_'+str(i):int((z['y'][:,j,i]==1).sum())
                 for i in range(z['y'].shape[2])}))
        publish(note,dict(cfg=spec,table=table(note.with_suffix('.csv'),rows),file=sha(path),
             delivered=int((z['when']>0).sum()),settled=int((z['due']>0).sum()),items=len(rows),
             hits=(z['y']==1).sum((0,1)).tolist(),seconds=monotonic()-t,utc=utc()))
    r=read(note)
    assert r['cfg']==spec and r['file']==sha(path) and r['table']==sha(note.with_suffix('.csv'))
    return r


def open_book(name,h,expected):
    p=array_key(name,h)
    assert expected['file']==sha(p)
    with np.load(p,allow_pickle=False)as z:return dict(z)


def summarize(x,offset):
    # Each hourly forecast, with interval maxima only for periods contained in the requested day.
    lo=offset
    a={k:x[:,lo:,j].astype(float) for j,k in enumerate(COLUMNS)}
    def col(v,op='mean'):
        ok=np.isfinite(v);n=ok.sum(1);valid=n>0
        y=np.where(ok,v,0.)
        out=y.sum(1)/np.maximum(n,1)
        if op=='max':out=np.where(ok,v,-np.inf).max(1)
        if op=='min':out=np.where(ok,v,np.inf).min(1)
        return np.where(valid,out,np.nan)
    result=[col(a[k]) for k in PCT]
    # The categorical phase is conditional. A missing phase does not mean liquid rain.
    liquid=a['PPO']*a['TYP']
    width=a['PPO'].shape[1]
    longest=np.zeros(len(x),float);streak=np.zeros_like(longest)
    for i in range(width):
        streak=np.where(a['PCO'][:,i]==1,streak+1.,0.)
        longest=np.maximum(longest,streak)
    longest[~np.isfinite(a['PCO']).all(1)]=np.nan
    extra=[col(a['PPO'],'max'),col(a['TMP']-a['DPT'],'min'),col(liquid,'max'),
           col(np.column_stack([a[k][:,1:]for k in ('TP2','LP2')]),'max'),col(a['P06'][:,5:],'max'),
           longest,col(a['PCO']*a['TYP']),col(a['CIG'],'min'),col(a['VIS'],'min'),col(a['WSP'],'max')]
    return np.column_stack(result+extra)


def reports(hour):
    assert read(REGISTER)['cfg']['program']==sha(Path(value_stationletters.__file__))
    values=defaultdict(list)
    for m in CALENDAR:
        p=marker(m,hour);g=p.with_suffix('.values.json')
        assert sha(g)==read(REGISTER)['records'][p.stem]and sha(p)==read(g)['marker']
        raw=SHELF/(p.stem+'.npz')
        assert read(g)['file']==sha(raw)and sha(record(m,hour))==read(p)['file']
        with np.load(raw,allow_pickle=False)as d:
            for k,v in d.items():values[k].append(v)
    return {k:np.concatenate(v)for k,v in values.items()}


def actual(y):
    # Are there enough reports for a full window? Missing reports are never treated as zeros.
    ok=(y[:,:,:,0]>=0).sum(-1)*DEN>=y.shape[2]*VALID
    out=y.max(2)
    out[:,:,2]=np.where(out[:,:,0]>0,0,out[:,:,2])
    return ok,out


def assemble(lag):
    assert lag in DELAY
    cal='C1'
    period=max(i for i in CYCLES if (24-i)*H>BUFFER+lag)
    forecast=reports(period)
    assert np.all(forecast['time']%DAY==period*H)
    days_=days(cal)
    keys=sorted({'K'+c for c in codes()})
    n,m=len(days_),len(keys)
    when=np.zeros((n,m),np.int64);ids=np.full((n,m),'',dtype='U64')
    first=(24-period)
    delta=forecast['time']+first*H
    place=np.flatnonzero(np.isin(delta,days_))
    i=days_.searchsorted(delta[place])
    j=np.searchsorted(keys,forecast['station'][place])
    assert np.unique(i*m+j).size==len(i)
    assert np.all(np.asarray(keys)[j]==forecast['station'][place])
    when[i,j]=forecast['when'][place]+lag
    ids[i,j]=forecast['signature'][place]
    x=np.full((n,m,len(HEAD)+len(WORDS)),np.nan)
    x[i,j]=summarize(forecast['x'][place],first)
    width=25-first
    assert width in (17,23) and width*H<=DAY
    # Observations in a station forecast are auxiliary data only. They are not city-level labels.
    assert read(OBSERVED)['file']==sha(REPORTS)and end()==stop(cal)
    with np.load(REPORTS,allow_pickle=False)as a:
        assert ['K'+r for r in a['codes']]==keys
        latest=days_+DAY+OFFSET+WAIT+lag
        stage=np.flatnonzero(latest<end())
        times=days_[stage,None]+np.arange(1,width+1)*H
        ind=a['hours'].searchsorted(times)
        assert np.array_equal(a['hours'][ind],times)
        complete,events=actual(a['y'][:,ind,:].transpose(1,0,2,3))
    lines=(when>0).astype(int)
    y=np.full((n,m,len(TEXT)),-1,np.int8);due=np.zeros_like(when)
    ok=complete&(when[stage]>0)
    y[stage]=np.where(ok[:,:,None],events,-1)
    due[stage]=np.where(ok,latest[stage,None],0)
    info={k:(name,v)for name,g in districts().items()for k,v in g.items()}
    geo=[info[c[1:]]for c in keys]
    entity=[f"{c} {d['name']}, {d['network']}, {d['range_km']:.0f} km {d['direction']} of {city}"
            for c,(city,d)in zip(keys,geo)]
    return pack(ids,keys,entity,HEAD+WORDS,TEXT,SITES,x,days_,when,lines,y,due,
                dict(region=[p[0]for p in geo],distance=[p[1]['range_km']for p in geo],
                     duration=width,cycle=period))


def module(h):
    cfg=dict(forecasts=sha(REGISTER),reports=sha(OBSERVED),window_fraction=[VALID,DEN],delay=BUFFER,
             proxy_stop=end(),support=sha(Path(value_stationletters.__file__)))
    return seal(WEATHER,'C1',h,cfg,assemble)


if __name__=='__main__':
    ArgumentParser().parse_args()
    for h in DELAY:
        row=module(h)
        print(utc(),h,*(row[k]for k in ('items','delivered','settled','hits','seconds')),flush=True)
