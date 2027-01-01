"""Print as-of measurements of intraday dislocations; each returned view cites one quote path.

No query can expose future or closing prints. A repeated underlying instrument is explicitly tagged.
"""
from value_tickbook import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,
        np,ArgumentParser,monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,MINUTE,
        MAX_STALE,PAUSE,MARKET,MARKETS,REGULAR,OFFSET,H,RESOLUTION,LAG,timeline,aligned,file as quote)
from value_data import SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats
from value_assimilate import state,previous,history,controls,posterior,limit
from value_sources import clean
from value_archive import signature
from value_cardsheet import (GUIDANCE,WEATHER,PUBLIC,SPC,VX,QUOTE,load as sheets,MARK as prior)
from value_prospect import eligible,moved
from value_revelation import reach
from value_skills import BOUND
from value_trials import absent,strict,freeze,review_calibration,pick,result,mark as snapshot
from value_backcast import delivery
import value_tickbook,value_cardsheet
import warnings

MOMENTS=(5,10,15,30,60,120,240,390,720)
STEP=RESOLUTION//MINUTE
LAYER='intraday'
GUIDE='outlook'
WITNESS='observation'
TERM='term structure'
WEEKLY='bulletin'
PATCH='map'
DRAIN='disclosure'
BULLETIN='statement'
SERIES='echo'
SLICE=1500
MIN=24
EPS=1.e-9
STAGES=('fit','cal','review')
DEPLOY=STAGES[1:]


def path(bid,n):
    # Incomplete price paths are unavailable. The last admitted minute ends strictly before cutoff.
    q=bid[:,-n-1:];good=np.isfinite(q).all(1)&(q>0).all(1)
    rel=100.*np.log(q/q[:,:1])
    step=np.diff(rel,axis=1)
    net=rel[:,-1];realized=np.sqrt((step*step).sum(1))
    low=np.min(rel,axis=1);high=np.max(rel,axis=1)
    def valid(x):return np.where(good,x,np.nan)
    out=dict(move=valid(net),size=valid(abs(net)))
    if n>=3:
        out.update(volatility=valid(realized),range=valid(high-low),recovery=valid(net-low),
              drawdown=valid(net-high),rise=valid(np.max(step,1)),fall=valid(np.min(step,1)),
              breadth=valid((step>0.).mean(1)),imbalance=valid(net/(realized+.01)))
    return out


def brief(group,code,title,axis,fields,links=1,repeat=None,kind=None):
    return dict(group=group,code=code,title=clean(title),axis=axis,fields=list(fields),cost=links,
                routine=repeat,origin=kind or group)


def record(spec,columns,when,additional=None):
    # Publish only numbers reconstructible from the actual returned text, never hidden precision.
    keys=list(columns)
    assert 0<len(keys)==len(set(keys))and len(keys)==len(spec['fields'])
    x=np.column_stack(list(columns.values())).round(6)
    assert len(x)==len(when)and not np.isinf(x).any()
    active=np.isfinite(x).any(1)
    assert np.all(when[active]>0)
    stamp=np.where(active,when,0).astype(np.int64)
    header=spec['title']+' ('+spec['code']+'). '
    costs=sum(21+len(k)for k in spec['fields'])+len(header)
    assert costs<=SLICE
    return dict(**spec,x=x,time=stamp,keys=keys,header=header,extra=additional)


def document(row,i):
    if not row['time'][i]:return None
    facts=[k+' '+format(v,'.6f')for k,v in zip(row['fields'],row['x'][i],strict=True)if np.isfinite(v)]
    text=row['header']+'. '.join(facts)+'.'
    assert len(text)<=SLICE and facts
    return dict(ts=int(row['time'][i]),text=text,content=signature(text),code=row['code'],title=row['title'])


def minutes(t):
    u=data(t);clock=u['times']
    field=dict(move='signed net return percent',size='absolute return percent',volatility='realized volatility',
       range='trading range',recovery='return since low',drawdown='return since high',rise='largest five minute gain',
       fall='largest five minute loss',breadth='fraction of rising bars',imbalance='return over volatility')
    # Use every clocked market with support, never select an instrument by task name.
    for code,title in MARKET.items():
        p,ts=aligned(code,clock)
        if (ts[:,-1]>0).sum()<MIN:continue
        for length in MOMENTS:
            n=length//STEP;values=path(p,n)
            heading=f'{title} {code} intraday bid movement during the last {length} minutes before cutoff buffer'
            spec=brief(LAYER,code,heading,str(length)+' minutes',[field[k]for k in values],1,
                         REGULAR.get(code),kind='quotes')
            yield record(spec,values,ts[:,-1])


def reduce(x,f):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        v=f(x,axis=1)
    return np.where(np.isfinite(x).any(1),v,np.nan)


def peak(x):return reduce(x,np.nanmax)
def trough(x):return reduce(x,np.nanmin)
def level(x):return reduce(x,np.nanmean)


def strip(row,k,a,b):
    return row['x'][:,a:b,row['fields'].index(k)]


def projected(row,a,b):
    def field(k):return strip(row,k,a,b)
    pop=field('pop');wet=field('wet')
    ice=field('ice');snow=field('snow')
    frozen=(ice+snow).clip(0.,1.)
    liquid=pop*(1.-frozen)
    quant=field('measurable')
    # Each six-hour probability is valid only if that full period is contained in the query.
    quant=quant.copy();quant[:,:5]=np.nan
    return dict(peak=peak(pop),intensity=level(pop),occurrence=level(wet),measurable=peak(quant),
       rain=peak(liquid),duration=level(liquid),liquid=level(wet*field('liquid')),
       freeze=peak(pop*frozen),snow=peak(pop*snow),ice=peak(pop*ice),
       conflict=peak(pop)-peak(liquid),phase=peak(liquid)-peak(pop*frozen),
       spread=trough(field('spread')),wind=peak(field('wind')),visibility=trough(field('visibility')),
       ceiling=trough(field('ceiling')),cold=trough(field('temp')),warm=peak(field('temp')),
       thunder=peak(field('thunder')),lightning=peak(field('lightning')))


GUIDEWORDS=('highest precipitation probability','mean precipitation probability','fraction of wet hours',
    'peak six hour measurable probability','peak liquid precipitation probability','mean liquid probability',
    'fraction forecast wet and rain type','peak frozen probability','peak snow probability','peak ice probability',
    'gap between peak precipitation and rain','liquid minus frozen peaks','minimum dewpoint spread F','maximum wind',
    'lowest visibility category','lowest ceiling','minimum deg F','maximum deg F','peak thunder','peak lightning')


def observations(row,a,b):
    def field(k):return strip(row,k,a,b)
    rain=field('drops');raw=field('amount')
    return dict(rain=peak(rain),duration=level(rain),wet=level(field('traces')),peak=peak(raw),
        intensity=level(raw),spread=trough(field('spread')),wind=peak(field('wind')),
        minimum=trough(field('temp')),maximum=peak(field('temp')),visibility=trough(field('visibility')),
        clouds=level(field('clouds')),freeze=peak(field('frozen')),
        pressure=field('pressure')[:,-1]-field('pressure')[:,0],
        drying=field('spread')[:,-1]-field('spread')[:,0])


OBSWORDS=('any rain or drizzle code','fraction of rain reports','trace or greater frequency',
    'maximum hourly precipitation','mean hourly precipitation','minimum dewpoint spread F','maximum wind knots',
    'minimum temperature F','maximum temperature F','minimum visibility','cloud coverage proxy',
    'any snow or freezing code','change in pressure mb','change in dewpoint spread F')


def extras(row):
    key,code,title=row['key'];w=row['width']
    if key==GUIDANCE:
        assert w==24
        for lo,hi in ((0,24),(0,6),(6,12),(12,18),(18,24),(0,12),(12,24)):
            axis=f'forecast hours {lo} to {hi} after decision'
            spec=brief(GUIDE,code,title+' '+axis,axis,GUIDEWORDS,kind='cards')
            yield record(spec,projected(row,lo,hi),row['time'])
    elif key==WEATHER:
        for length in (1,3,6,12):
            if length>w:continue
            axis=f'previous {length} hours'
            spec=brief(WITNESS,code,title+' '+axis,axis,OBSWORDS,kind='cards')
            yield record(spec,observations(row,w-length,w),row['time'])
    elif key==PUBLIC:
        v=strip(row,'reading',0,w)
        for length in (2,4,8):
            if length>w:continue
            axis=f'previous {length} releases'
            spec=brief(WEEKLY,code,title+' '+axis,axis,('latest reported','net change','peak','low',
                               'deviation vs mean','recent release age days'),length,kind='cards')
            x=v[:,-length:]
            yield record(spec,dict(reported=x[:,-1],delta=x[:,-1]-x[:,0],peak=peak(x),low=trough(x),
              deviation=x[:,-1]-level(x),age=strip(row,'age',w-1,w).ravel()),row['time'])
    elif key in (SPC,VX):
        group=PATCH if key==SPC else TERM
        if key==VX:
            x={k:strip(row,k,0,w)for k in row['fields']}
            close=x['settle']
            fields={k:v[:,0]for k,v in x.items()}
            fields.update(short=close[:,1]-close[:,0],long=close[:,-1]-close[:,0],average=level(close),
                     backward=level((np.diff(close,axis=1)<0.).astype(float)))
            fields['backward'][~np.isfinite(close).all(1)]=np.nan
        else:fields={k:peak(strip(row,k,0,w))for k in row['fields']}
        yield record(brief(group,code,title,row['axis'],fields,int(np.max(row['weight'])),kind='cards'),
             fields,row['time'])


def episodes(t):
    for row in sheets(t):yield from extras(row)
    yield from minutes(t)
