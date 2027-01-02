"""One typed receipt per observation. Only use archives aligned to an actual task clock.
Keys control the requested period, object and statistic; narrative words remain open.
"""
from value_halfperiods import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,save,
    re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,PAPER,CLOCKS,get,ZONE,KEEP,
    SKY,NATURE,DURATION,PERIODS,AGGREGATES,BODY,STATS,NAMES as CLIMATE,data,LOCK,values,MARK)
from value_clockfacts import (NAMES,FUTURES,ASSETS,FACT,SPAN,PEER,METRICS,CUTS,INTRO,DESC,EXTRA,
    PARTIAL,ALL,compare,panel,raw,HORIZON)
from value_topicbank import vocab,receipts,archive
from value_topicmore import records,END
from value_replyloss import eligible,TRAIN,CLOSE,EARLY,prior,combine
from value_eventjoin import COLUMNS,news
from value_data import SPEC,digest
import value_halfperiods,value_clockfacts,value_topicmore,value_topicbank,value_replyloss,value_eventjoin

RECEIPT=ZONE/'fields'
BILL=KEEP/'fields'
ORDER=(POINT,WX,GROUP,CONTRACT,PAPER)
PUBLIC={
 POINT:'Public point forecasts, separate first and last 12h of target day. Rain and snow are coded mentions.',
 WX:'Recent station reports. Observed weather, no forecast.',
 GROUP:'US industry fund returns and activity. Sector dispersion and relative performance, no fund flows.',
 CONTRACT:'Continuous US index futures during distinct intraday periods. No identity of traders.',
 PAPER:'Frequency of literal words in full recent public reports. Mentions only, not confirmed decisions.'}

def ready(t,k):
    return t in eligible()and get(t,k)is not None


def align(times,stamp):
    # A partial timeline cannot erase the rest of the requests.
    assert np.all(np.diff(stamp)>0)
    j=np.searchsorted(stamp,times).clip(max=len(stamp)-1)
    i=np.flatnonzero(stamp[j]==times)
    return i,j[i]


def forecasts():
    terms=[]
    for q in PERIODS:
        for measure in STATS:terms.append(q+' 12h '+measure.removeprefix('12h '))
    for q in PERIODS:
        for a in AGGREGATES:
            for k in NATURE:terms.append(' '.join((q,'12h',a,k)))
    return list(zip(CLIMATE,terms))


def reports():
    # Preserve auditable identifiers of existing station table. Exclude distance and lag as predictors.
    units=('temperature C','temperature minus dewpoint C','visibility miles','cloud ceiling hundreds of feet',
        'wind speed knots','gust excess knots','east wind component knots','north wind component knots','altimeter hundredths inch',
        'three hour dew spread change','three hour temperature change','three hour altimeter change',
        'past hour moderate or heavy rain bins','past three hour moderate or heavy rain bins',
        'past six hour moderate or heavy rain bins','past 24 hour moderate or heavy rain bins',
        'past six hour shower bins','past six hour thunder and rain bins','past six hour drizzle bins',
        'past six hour mixed or freezing rain bins','past six hour light rain bins','past six hour heavy rain bins')
    columns=COLUMNS[WX][4:]
    assert len(columns)==len(units)
    return list(zip(columns,units))


def nearest(n,row,distance):
    # Stable tie by existing published station name. Do not substitute a second site if a field is absent.
    j=np.lexsort((distance,row))
    s=j[np.r_[True,np.diff(row[j])!=0]]
    ix=np.full(n,-1,int)
    ix[row[s]]=s
    return ix


def means(x,row,n):
    den=np.zeros((n,x.shape[1]),int)
    num=np.zeros_like(den,float)
    ok=np.isfinite(x)
    np.add.at(den,row,ok)
    np.add.at(num,row,np.where(ok,x,0.))
    return np.where(den>0,num/np.maximum(1,den),np.nan)


def station(t,k,lag,times):
    r=get(t,k,lag);i=r['row'];n=len(times)
    a=values(t,lag)if k==POINT else r['x'][:,4:]
    description=forecasts()if k==POINT else reports()
    assert a.shape==(len(i),len(description))
    current=np.zeros(n,int)
    np.maximum.at(current,i,r['at'])
    width=np.bincount(i,minlength=n)
    close=nearest(n,i,r['x'][:,0])
    assert np.all((close>=0)==(width>0))
    for area,x in (('region',means(a,i,n)),('near',np.where(close[:,None]>=0,a[close],np.nan))):
        for j,(name,desc) in enumerate(description):
            where='available station closest to city'if area=='near'else'mean of available stations'
            yield area+'_'+name,where+', '+desc,x[:,j],width,current


def markets(t,k,lag,times):
    d=raw();n=len(times)
    i,j=align(times,d['times'])
    r=get(t,k,lag)
    assert len(i)>0 and set(r['row'])<=set(i)
    assert np.all(np.diff(i)>0)
    for prefix,stamp,a in panel(k,lag):
        when=np.zeros(n,int);when[i]=stamp[j]
        label=INTRO[prefix] if prefix!='last'or not lag else 'visible hour ending 80 minutes before close'
        def measure(key,desc,v):
            y=np.full(n,np.nan)
            y[i]=v[j]
            # Available input counted as aligned one-hour panel slots, including non-trading minutes.
            slots=np.where(when>0,len(a)*SPAN,0)
            return prefix+'_'+key,label+' '+desc,y,slots,when
        for s in a:
            what=ASSETS[s]if s!=PEER else 'SPY broad market fund'
            for u,m in enumerate(METRICS):
                unit=(' in points'if k==CONTRACT else' in log percent')if m in ('move','range')else''
                yield measure(s.lower()+'_'+m,what+' '+DESC[m]+unit,a[s][:,u])
            if k==GROUP and s!=PEER:
                yield measure(s.lower()+'_lead',what+' return minus SPY',a[s][:,0]-a[PEER][:,0])
        if k==GROUP:
            comp=compare(np.column_stack([a[s][:,0]for s in NAMES]),a[PEER][:,0])
            for m,x in comp.items():yield measure(m,EXTRA[m],x)


def media(t,lag,times):
    names,g=records(t)if not lag else archive(t,lag)
    r=get(t,PAPER,lag)
    current=np.zeros(len(times),int)
    np.maximum.at(current,r['row'],r['at'])
    allowed=set(vocab()[0][t].get(PAPER,[]))
    for j,(k,w)in enumerate(names):
        if k!=PAPER or w not in allowed:continue
        yield w,'mean mentions of '+w+' per document',g['value'][:,j],g['available'][:,j],current


# Three already recorded shards used a stricter comparison on EMPTY placeholders only.
STRICT_EMPTY='d567544bbd1b989b76de2bd7c21e0b1d39a1cda996d5b771919d826b2419bf09'


EXACT_TEXT='496b084681f11b21e1fed5be20c7a76831c484a5442a90de550b7ac69bb2a765'


def compatible(first,second):
    # A sensitivity request has the same identifiers but must describe its own earlier endpoint.
    expected=[]
    for r in first:
        m=r['meaning']
        if r['kind'] in MARKET and r['word'].startswith('last_'):
            assert m.startswith(INTRO['last'])
            m=m.replace(INTRO['last'],'visible hour ending 80 minutes before close',1)
        expected.append(r|dict(meaning=m))
    return second==expected


def valid_time(at,c,times,support):
    known=times>0
    return (np.all(times>=0)and np.all(support[~known])and np.all(c>=0)and np.all(at>=0)and
            np.all(at[known]<times[known])and np.array_equal(c>0,at>0)and not np.any(c[~known]))


def collect(t,lag):
    d=data(t);times=d['times'];n=len(times)
    keys=[];cols=[];capacity=[];clock=[];log=[]
    for k in ORDER:
        if not ready(t,k):continue
        if k==PAPER:source=media(t,lag,times)
        elif k in MARKET:source=markets(t,k,lag,times)
        else:source=station(t,k,lag,times)
        first=len(keys)
        for word,explain,x,c,at in source:
            assert x.shape==c.shape==at.shape==(n,)
            assert valid_time(at,c,times,d['source']=='support')
            assert np.all(np.isfinite(x)|(np.isnan(x)))and np.all(np.isnan(x[c==0]))
            keys.append(dict(kind=k,word=word,meaning=explain))
            cols.append(x);capacity.append(c);clock.append(at)
        if len(keys)==first:continue
        p=np.column_stack(cols[first:])
        card=np.column_stack(capacity[first:])
        assert (card==card[:,0:1]).all()
        log.append(dict(task=t,kind=k,delay=lag,total=n,m=len(keys)-first,
            possible=int((card[:,0]>0).sum()),present=int(np.isfinite(p).any(1).sum()),
            full=int(np.isfinite(p).all(1).sum())))
    assert len(set((r['kind'],r['word'])for r in keys))==len(keys)
    return keys,dict(value=np.column_stack(cols),bill=np.column_stack(capacity),at=np.column_stack(clock),
             times=times),log


def spec(lag):
    return dict(code=sha(Path(__file__)),lag=lag,seed=SEED,seeds=list(SEEDS),preflight=sha(value_replyloss.FIRST_PASS),
          hours=sha(FACT),halves=sha(MARK),relations=sha(LOCK),word=sha(END),task=list(TASKS),
          modules=[sha(Path(a.__file__))for a in (value_halfperiods,value_clockfacts,value_topicmore,
                 value_topicbank,value_replyloss,value_eventjoin)])


def folder(lag):
    assert lag in CLOCKS
    return RECEIPT/str(lag)


def path(t,lag):return KEEP/'fields'/str(lag)/(t+'.npz')


@lru_cache(2)
def produce(lag):
    f=folder(lag)/'complete.json'
    cfg=spec(lag)
    if not f.exists():
        tic=monotonic();files={};logs=[]
        for t in TASKS:
            if t not in eligible():continue
            receipt=f.parent/(t+'.json')
            if not receipt.exists():
                fields,r,log=collect(t,lag)
                write_file(path(t,lag),r)
                publish(receipt,dict(spec=cfg,fields=fields,log=log,cache=sha(path(t,lag))))
            a=read(receipt)
            old=(lag==0 and a['spec']==(cfg|dict(code=STRICT_EMPTY))and (data(t)['times']>0).all())
            assert (a['spec']==cfg or old)and sha(path(t,lag))==a['cache']
            files[t]=sha(receipt)
            logs.extend(a['log'])
            print(utc(),t,len(a['fields']),round(monotonic()-tic,1),flush=True)
        publish(f,dict(spec=cfg,summary=table(f.with_suffix('.csv'),logs),files=files,
             seconds=monotonic()-tic,utc=utc()))
    m=read(f)
    assert m['spec']in(cfg,cfg|dict(code=EXACT_TEXT))and m['summary']==sha(f.with_suffix('.csv'))
    return m


@lru_cache(14)
def fields(t,lag=0):
    m=produce(lag)
    f=folder(lag)/(t+'.json')
    assert m['files'][t]==sha(f)
    u=read(f)
    assert u['cache']==sha(path(t,lag))
    with np.load(path(t,lag),allow_pickle=False)as p:r=dict(p)
    assert r['value'].shape==r['bill'].shape==r['at'].shape==(len(r['times']),len(u['fields']))
    if lag:
        assert compatible(fields(t)[0],u['fields'])
        np.testing.assert_array_equal(fields(t)[1]['times'],r['times'])
    return u['fields'],r


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--delay',type=int,choices=CLOCKS,default=0)
    v=p.parse_args()
    for name in TASKS:
        if name in eligible():fields(name,v.delay)
    print(utc(),produce(v.delay)['seconds'])
