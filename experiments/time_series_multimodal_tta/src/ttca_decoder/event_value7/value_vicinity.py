"""Issue-time field bundles with the same lookups and costs for each policy, for arbitrary forecast clocks."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,CACHE,
      monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_mosaic import SITES,REGIONS,locations
from value_sources import SESSION,save,hashkey
from value_outreach import FILE,CASES,PLAN,plans_ as prompts
import value_outreach,value_mosaic
import re,json,csv,os,gzip,io,time,requests
from urllib.parse import urlencode,urlparse,urljoin
from datetime import datetime,timezone,timedelta
from collections import OrderedDict
from hashlib import sha256
from fcntl import flock,LOCK_EX,LOCK_NB
from contextlib import contextmanager
from zoneinfo import ZoneInfo
from math import radians,degrees,atan2,cos,sin,asin,hypot
from value_corridor import (AREA,STATIONS,LOCAL,START,STOP,SERVICE,POINTS,BASE,exclusive,fetch,
   geodesic,window,sites,date_clock)
from value_bulletin import GROUPS
import value_corridor,value_bulletin
from value_specials import REGISTRY,streams,config as raw_spec
import value_specials
from value_weathercodes import DONE,WAIT,WINDOW,HOUR,FIELDS,observation,BOOK as METAR
from value_settlements import PROOF,journal,ASSETS,SPAN,LAG as TFX_LAG
from value_sensors import document,merge,MIN_READINGS
from value_assimilate import state
import value_weathercodes,value_settlements,value_sensors,value_assimilate

ROOM=PLAN/'approaches'
INDEX=ROOM/'archive.json'
HORIZON=6
DELAYS=(0,2)
NAME='METAR'
TFX='TFX'
ORIGINAL='recent'
OLDER='buffer'
RULES=(ORIGINAL,OLDER)
LEVELS=('previous settlement vs new percent','open to close percent','day range percent',
        'closing basis percent','close location versus midpoint','log traded contracts','log open interest',
        'log volume over open interest','cash dividend to settlement percent','interest to settlement percent')
SUPPORT='support'


def tile(name,team):
    # Group by geographic metadata only. Do not replace a missing station with a future survivor.
    for k,s in team.items():
        title=name+' K'+k+' '+s['name']+' '+s['direction']+' '+str(round(s['range_km']))+' km'
        yield 'K'+k,title,[k]
    for direction in ['center',*POINTS]:
        codes=[k for k,v in team.items() if v['direction']==direction]
        if len(codes)>1:yield direction,name+' '+direction+' approaches',codes
    for ring in [1,2]:
        codes=[k for k,v in team.items() if v['ring']==ring]
        if len(codes)>1:yield 'ring'+str(ring),name+' surrounding '+('inner'if ring==1 else 'outer')+' stations',codes


def average(x):
    n=np.isfinite(x).sum(1)
    return np.divide(np.nansum(x,1),n,out=np.full(n.shape,np.nan),where=n>0)


def snapshot(values,stamp,record,fragments,now,abbreviation):
    # Each contributing station clock and source row can be retrieved by hashing the local raw receipts.
    mat=values[:,:,now];ts=stamp[:,:,now]
    line=record[:,:,now];current=fragments[:,:,now]
    assert np.all((line>=0)==(ts>0)) and np.array_equal(current>0,line>=0)
    covered=ts>0
    at=ts.max(1)
    names=np.full(len(at),'',dtype='U64')
    for i in np.flatnonzero(at>0):
        names[i]=digest([abbreviation,line[i].tolist()])
    return average(mat),at,names,covered


def readings(t,delay):
    d=data(t);when=d['times'];regions=read(REGISTRY)['districts']
    for name in sorted({REGIONS[o]for o in locations(t)if o in REGIONS}):
        team=regions[name]
        for tag,title,stations in tile(name,team):
            packets=[observation(code)for code in stations]
            index=packets[0]['clock'].searchsorted(when)
            for obj in packets:np.testing.assert_equal(obj['clock'][index],when)
            x,stamp,row,count=(np.stack([q[v][index]for q in packets],axis=1)for v in ('x','stamp','row','count'))
            issuer='IEM METAR '+' '.join('K'+k for k in stations)
            top,at,receipt,ok=snapshot(x,stamp,row,count,delay,issuer)
            assert np.all((at==0)|(at<when-WAIT-delay*HOUR))
            low,earlier,old_,before=snapshot(x,stamp,row,count,delay+HORIZON,issuer)
            label=title+' surface observation'
            yield document(NAME,issuer,label,'last hourly observation',FIELDS,top,at,receipt,
                      'METAR/'+tag+'/latest',len(stations))
            valid=ok&before
            complete=valid.any(1)
            joint=np.where(valid[:,:,None],x[:,:,delay]-x[:,:,delay+HORIZON],np.nan)
            delta=average(joint)
            at=np.where(complete,at,0)
            names=np.full(len(complete),'',dtype='U64')
            for i in np.flatnonzero(complete):
                names[i]=digest([receipt[i],old_[i]])
            assert np.all(earlier[complete]<at[complete])
            yield document(NAME,issuer,label+' trend','6 hour change at matched stations',FIELDS,
                           delta,at,names,'METAR/'+tag+'/change',2*len(stations))


def prints(rows):
    # During roll overlap take the same-day highest volume eligible contract.
    # Use its own previous settlement. Never splice price jumps across different contracts.
    best={}
    for d in rows:
        if not d['admit']or not d['volume']or not d['previous']or d['previous']<=0:continue
        if d['interest']is None or d['interest']<0:continue
        k=d['issued']
        if k not in best or d['volume']>best[k]['volume']:best[k]=d
    return [best[k]for k in sorted(best)]


def price_vector(r):
    p=r['price'];prev=r['previous'];a=r['close'];b=r['first'];h=r['high'];l=r['low']
    return [100*np.log(p/prev),100*np.log(a/b),100*np.log(h/l),100*np.log(a/p),
         (a-.5*(h+l))/(h-l)if h>l else np.nan,np.log1p(r['volume']),np.log1p(r['interest']),
         np.log1p(r['volume'])-np.log1p(r['interest']),
         100*r['dividend']/p if r['dividend']is not None else np.nan,
         100*r['rate']/p if r['rate']is not None else np.nan]


def futures(t,delay):
    when=data(t)['times']
    for symbol in ASSETS:
        rows=prints(r for r in journal()if r['index']==symbol)
        ticks=np.array([r['issued']for r in rows])
        values=np.array([price_vector(r)for r in rows])
        receipts=np.array([digest([r['part'],r['line']])for r in rows])
        j=ticks.searchsorted(when-delay*DAY//2,'left')-1
        good=(j>=0)&(when-ticks[j]<SPAN)
        at=np.where(good,ticks[j],0)
        assert np.all(at[good]<when[good])
        yield document(TFX,'TFX '+symbol,symbol+' daily futures Tokyo Financial Exchange',
             'last delayed settlement',LEVELS,np.where(good[:,None],values[j],np.nan),at,
             np.where(good,receipts[j],''),'TFX/'+symbol,1)


def gather(t):
    u=data(t);z=state(t,'early')
    n=len(u['times']);pre=z['ix'];seen=set()
    group=[];meta=[]
    packets={rule:defaultdict(list)for rule in RULES}
    feeds=[walk(t,lag)for lag in DELAYS]
    for items in zip(*feeds,strict=True):
        source=items[0]
        prev=source['x'][pre]
        if np.isfinite(prev).any(1).sum()<MIN_READINGS:continue
        keys=np.flatnonzero(np.isfinite(prev).sum(0)>=MIN_READINGS)
        if len(keys)==0:continue
        a=source['origin']
        assert a not in seen
        seen.add(a)
        for rule,r in zip(RULES,items,strict=True):
            y=r.pop('x')[:,keys];at=r.pop('at');ref=r.pop('receipt')
            present=(at>0)&(u['source']!=SUPPORT)&np.isfinite(y).any(1)
            assert np.all(at[present]<u['times'][present]) and (ref[present]!='').all()
            for k in ('terms','display'):r[k]=[r[k][j]for j in keys]
            if rule==ORIGINAL:
                group.extend([len(meta)]*len(keys));meta.append(r)
            else:assert r==source
            dest=packets[rule]
            dest['x'].append(np.where(present[:,None],y,np.nan))
            dest['at'].append(np.where(present,at,0))
            dest['receipt'].append(np.where(present,ref,''))
    out=dict(ids=u['ids'],group=np.array(group,int))
    for rule,fields in packets.items():
        for k,dtype in [('x',float),('at',np.int64),('receipt','U64')]:
            out[rule+'_'+k]=np.column_stack(fields[k])if fields[k]else np.empty((n,0),dtype=dtype)
    return meta,out


def walk(t,delay):
    yield from readings(t,delay)
    yield from futures(t,delay)


def spec():
    return dict(program=sha(Path(__file__)),seed=SEED,archive=sha(DONE),bars=sha(PROOF),
            inputs=sha(SETUP),hours=HORIZON,delays=list(DELAYS),minimum=MIN_READINGS,
            code=[sha(Path(v.__file__))for v in (value_weathercodes,value_settlements,value_sensors,value_assimilate)])


def run():
    st=monotonic();cfg=spec()
    if INDEX.exists():
        assert read(INDEX)['spec']==cfg
        return
    assert not(OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        path=ROOM/(t+'.json');dest=path.with_suffix('.npz')
        if not path.exists():
            m,v=gather(t)
            publish(path,dict(spec=cfg,meta=m,data=save_npz(dest,**v)))
        b=read(path)
        assert b['spec']==cfg and sha(dest)==b['data']
        files[t]=sha(path)
        print(utc(),t,len(b['meta']),sum(len(r['terms'])for r in b['meta']),round(monotonic()-st,1),flush=True)
    publish(INDEX,dict(files=files,spec=cfg,utc=utc(),seconds=monotonic()-st))


@lru_cache(14)
def load(t,rule=ORIGINAL):
    assert rule in RULES
    note=read(INDEX);path=ROOM/(t+'.json')
    assert note['spec']==spec()and note['files'][t]==sha(path)
    meta=read(path);dest=path.with_suffix('.npz')
    assert sha(dest)==meta['data']
    with np.load(dest,allow_pickle=False)as z:
        u={k:z[rule+'_'+k]for k in ('at','x','receipt')}
        np.testing.assert_equal(z['ids'],data(t)['ids'])
        return meta['meta'],dict(u,ids=z['ids'],group=z['group'])


if __name__=='__main__':ArgumentParser().parse_args();run()
