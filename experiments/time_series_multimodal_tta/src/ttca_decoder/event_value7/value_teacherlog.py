"""Verification events in already elapsed training intervals. This table never serves a live search."""
from value_surface import (ROOT,VAULT,SEED,SETUP,TASKS,OUT,CACHE,Path,read,sha,publish,table,np,ArgumentParser,
     monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SITES,ADDITIONAL,observations,receipt,
     GROUPS,locations)
from value_askwhen import labels,GUIDANCE,QUOTE,WEATHER,PUBLIC,RECORD,limit
from value_nearby import PACK,DELAY
from value_marketwire import sample,fetch_price,MINUTE,MAX_STALE,PAUSE,MARKETS
from value_weeklyclaims import FIELD,REPORT,library
from value_sequences import REGIONS,H
from value_data import save_npz,limits
from value_wire import check,target
from unittest.mock import patch
import value_surface,value_nearby,value_wire,value_marketwire,value_weeklyclaims
import pandas as pd

STORE=ROOT/'teachers'
SIGN=STORE/'complete.json'
VOLUME=VAULT/'resolved'
MARKET={**MARKETS,'USDJPY':'dollar vs. yen','SPXUSD':'S&P 500 quoted proxy','JPXJPY':'Nikkei quoted proxy'}
YEARS=(2019,2020,2021)
SURFACE='station'
TAPE='price'
WEEKLY='bulletin'
ACTUAL=(SURFACE,TAPE,WEEKLY)
FIELDS={
    SURFACE:dict(drops='rain or drizzle code',measurable='measurable precipitation indicator',
        amount='hourly precipitation inches',traces='precipitation including trace indicator',
        spread='dewpoint depression F',temp='temperature F',wind='wind speed knots',pressure='pressure mb',
        visibility='visibility miles',clouds='low cloud code',frozen='snow or freezing code'),
    TAPE:dict(move='close to close return percent',range='session price range in percent',
        high='peak return percent',low='lowest cumulative return percent',vol='realized volatility percent',
        recent='last hour return percent',breadth='fraction of positive price changes'),
    WEEKLY:dict(reading='value in a newly published bulletin in percent')}


def menu(t):
    groups={k[0]for k in labels(t)}
    for code in sorted(set(locations(t))&set(GROUPS)):
        for name in GROUPS[code]:
            yield SURFACE,name,REGIONS[code]+' '+name+' routine hourly weather reports'
    if QUOTE in groups:
        for key,name in MARKET.items():yield TAPE,key,name+' '+key+' intraday bid price path'
    if PUBLIC in groups:
        for key in FIELD:yield WEEKLY,key,'CDC newly published '+key


def eligible(t):
    u=data(t)
    freeze=limit(t,'review')
    idx=np.flatnonzero((u['source']!='support')&(u['end']<freeze))
    assert len(idx)>0 and max(idx)<limits(t)[1]
    assert np.all(u['times'][idx]>0)and np.all(u['times'][idx]<=u['start'][idx])
    return idx,freeze


def raw(symbol,year):return PACK/'minute'/f'{symbol}_{year}.zip'


def verified(symbol,year):
    assert symbol not in MARKETS
    f=raw(symbol,year)
    d=read(f.with_suffix('.json'))
    assert d['key']==f'DAT_ASCII_{symbol}_M1_{year}.csv'and d['clock']=='EST (UTC-5 year round)'
    assert sha(f)==d['sha256']
    return dict(d,status='ok')


def parent(symbol,year):
    if symbol in MARKETS:return target(symbol,year)
    return raw(symbol,year)


@lru_cache(12)
def feed(symbol):
    if symbol in MARKETS:
        parts=[fetch_price(symbol,y)for y in YEARS]
    else:
        with patch.object(value_marketwire,'check',verified),patch.object(value_marketwire,'target',raw):
            parts=[fetch_price(symbol,y)for y in YEARS]
    x=pd.concat(parts)
    x=x.loc[~x.index.duplicated(keep=False)].sort_index()
    assert np.all(x.values>0) and x.index.is_unique
    return x.index.to_numpy(),x.values


def station_window(ts,values,start):
    # One routine report per hour. Never replace a missing hourly code with observed sunshine.
    n=len(start)
    idx=np.searchsorted(ts,start[:,None]+np.arange(1,25)*H,side='left')-1
    time=ts[idx.clip(min=0)]
    mask=(idx>=0)&(time>=start[:,None]+np.arange(24)*H)
    assert np.all(time[mask]<np.repeat(start+DAY,24).reshape(n,24)[mask])
    eligible=mask.sum(1)>=20
    out=np.where((mask&eligible[:,None])[...,None],values[idx.clip(min=0)],np.nan)
    clock=np.where(mask,time+DELAY,0).max(1)
    return out,np.where(eligible,clock,0)


def surface(site,start,end):
    ticks,rows,_=observations(site)
    assert np.all(end-start==DAY)
    return station_window(np.array(ticks),np.array([rows[t]for t in ticks]),start)


def market_window(tape,level,start,end):
    # First quote is known at the historical decision. The terminal quote was available by settlement.
    n=len(start)
    endpoints,clocks=sample(tape,level,np.column_stack([start,end,end-H]))
    valid=np.isfinite(endpoints[:,:2]).all(1)
    x=np.full((n,1,len(FIELDS[TAPE])),np.nan)
    receipt=np.zeros(n,np.int64)
    for i in np.flatnonzero(valid):
        times=np.arange(start[i],end[i]+1,5*MINUTE)
        assert times[-1]==end[i]
        v,stamp=sample(tape,level,times)
        a=v[np.isfinite(v)]
        if len(a)<13:continue
        assert stamp.max()<=end[i] and a[0]==endpoints[i,0]and a[-1]==endpoints[i,1]
        rel=100.*(a/a[0]-1.)
        change=100.*np.diff(np.log(a))
        x[i,0]=[rel[-1],np.ptp(rel),rel.max(),rel.min(),np.linalg.norm(change),
                  100.*(a[-1]/endpoints[i,-1]-1.),np.mean(change>0.)]
        receipt[i]=stamp.max()
    return x,receipt


@lru_cache(3)
def release(name):
    entries={}
    for d in library().values():
        if name not in d['measurements']:continue
        m=d['measurements'][name]
        key=(d['content'],m['digest'])
        entries[key]=min(entries.get(key,(np.inf,np.inf)),(d['available'],m['value']))
    return sorted(entries.values())


def bulletins(name,start,end):
    x=np.full((len(start),1,1),np.nan)
    stamp=np.zeros(len(start),np.int64)
    for i,(a,b)in enumerate(zip(start,end,strict=True)):
        after=[(t,v)for t,v in release(name)if a<t<=b]
        if not after:continue
        earliest=after[0][0]
        if sum(t==earliest for t,_ in after)>1:continue
        stamp[i]=earliest;x[i,0,0]=after[0][1]
    return x,stamp


def manifest():
    return dict(software=sha(Path(__file__)),seed=SEED,index=sha(RECORD),clock=sha(SETUP),
          helpers=[sha(Path(m.__file__))for m in (value_surface,value_nearby,value_wire,value_marketwire,
                   value_weeklyclaims)],fields=FIELDS,hourly_delay=DELAY,quote_delay=PAUSE,maximum_age=MAX_STALE,
          stations={site:sha(receipt(site))for site in (*SITES,*ADDITIONAL)},
          markets={code:[sha(parent(code,y).with_suffix('.json'))for y in YEARS]for code in MARKET},
          reports=sha(REPORT),scope='strictly before the last training fifth')


def observe(t):
    idx,cut=eligible(t)
    u=data(t)
    start=u['times'][idx]
    end=start+(u['end'][idx]-u['start'][idx])
    arr=dict(ix=idx,ids=u['ids'][idx],start=start,finish=end)
    used=[];rows=[]
    for j,(kind,key,title)in enumerate(menu(t)):
        if kind==SURFACE:x,ts=surface(key,start,end)
        elif kind==TAPE:x,ts=market_window(*feed(key),start,end)
        elif kind==WEEKLY:x,ts=bulletins(key,start,end)
        else:raise KeyError(kind)
        # When observation latency is nonzero, both horizon settlement and the last report must have passed.
        seen=(ts>0)&(ts<cut)&(ts>start)
        ok=seen&(u['end'][idx]<cut)
        ready=np.where(ok,np.maximum(ts,u['end'][idx]),0)
        x[~ok]=np.nan
        assert np.array_equal(np.isfinite(x).any((1,2)),ready>0)
        assert max(ready)<cut and np.isfinite(x[~ok]).sum()==0
        arr['x'+str(j)]=x
        arr['available'+str(j)]=ready
        used.append([kind,key,title])
        rows.append(dict(task=t,id=j,type=kind,symbol=key,examples=len(idx),published=int(ok.sum()),
                     max_settlement=int(max(ready)),limit=int(cut),width=x.shape[1]))
    return arr,used,rows


def run():
    tic=monotonic();cfg=manifest()
    if SIGN.is_file():
        for t in TASKS:load(t)
        return
    assert not (OUT/'frozen.json').exists()
    files={};summary=[]
    for t in TASKS:
        dest=VOLUME/(t+'.npz')
        meta=STORE/(t+'.json')
        if not meta.is_file():
            tick=monotonic();arr,used,rows=observe(t)
            if dest.is_file():
                with np.load(dest,allow_pickle=False)as cached:
                    for k,v in arr.items():np.testing.assert_array_equal(cached[k],v)
            else:save_npz(dest,**arr)
            publish(meta,dict(cfg=cfg,file=sha(dest),menu=used,rows=rows,utc=utc(),seconds=monotonic()-tick))
        q=read(meta)
        assert q['cfg']==cfg and q['file']==sha(dest)
        files[t]=sha(meta)
        summary+=q['rows']
        print(utc(),t,len(q['rows']),sum(r['published']for r in q['rows']),round(monotonic()-tic,2))
    publish(SIGN,dict(cfg=cfg,files=files,table=table(SIGN.with_suffix('.csv'),summary),
                      utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def load(t):
    q=read(SIGN);f=STORE/(t+'.json')
    assert sha(f)==q['files'][t] and q['cfg']==manifest()
    d=read(f);src=VOLUME/(t+'.npz')
    assert d['file']==sha(src) and [tuple(k)for k in d['menu']]==list(menu(t))
    with np.load(src,allow_pickle=False)as h:return dict(h)


def settle(t,ix,cut):
    # The only API used in fitting. Never exposes incident values or availability from later periods.
    u=data(t);d=load(t)
    assert max(u['end'][ix])<cut<=limit(t,'review')
    j=np.searchsorted(d['ix'],ix)
    np.testing.assert_array_equal(d['ix'][j],ix)
    np.testing.assert_array_equal(d['ids'][j],u['ids'][ix])
    for a,item in enumerate(menu(t)):
        times=d['available'+str(a)][j]
        ok=(times>0)&(times<cut)
        visible=np.where(ok,times,0)
        x=np.where(ok[:,None,None],d['x'+str(a)][j],np.nan)
        assert not np.isfinite(x[~ok]).any()and max(visible)<cut
        yield item,x,visible


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
