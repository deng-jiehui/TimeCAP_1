"""Ex-ante measurements with common semantics, physical units, cutoffs and billable records.
All transformations describe the release itself. None is an update rule or depends on a label.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_joincheck import DESK
from value_atlas import document
from value_vintages import archive, MARK as EDITIONS, table as legend, locations
from value_tickbook import MARKET,REGULAR,OFFSET,RESOLUTION,MAX_STALE,LAG,file as venue
from value_supplier import path as series,additional,NOTE as OFFERS
from value_facets import NOTE as TYPES,collection,POINT,AERO,DATES,SPAN
from value_dispatches import load as words,ids as pointers,open_archive,marker as articles
from contextlib import closing
from datetime import datetime,timezone
import value_vintages,value_tickbook,value_supplier,value_facets,value_dispatches
import re

PORT=DESK/'scales'
INVENTORY=PORT/'measurements.json'
H=3600
MIN_READINGS=24
WINDOWS=(30,120,390,720,1440)
NUMERAIRE=100.
BOTH=12*H
FRACTION=.8
SIZE=24
MEASURE='interval price movement'
BULLETIN='local weather outlook'
CONTRACT='numerical forecast'
CALENDAR='public timetable'
ASPECTS=('RAIN','RAIN SHWRS','TSTMS','DRIZZLE','SPRINKLES','SNOW','SNOWSHWRS','SNOW SHWRS',
         'FLURRIES','FRZNG RAIN','FRZNG DRZL','SLEET')


def from_prices(p,stamp):
    """Aggregate a released interval. Adjacent repeats may not count as fresh observations."""
    assert p.ndim==2 and p.shape==stamp.shape and p.shape[1]>=2
    n=p.shape[1]-1
    dif=np.diff(stamp,axis=1)
    active=(dif>0)&(dif<=2*RESOLUTION)&(stamp[:,:-1]>0)
    count=active.sum(1)
    present=(stamp[:,0]>0)&(stamp[:,-1]>0)&(count>=n*FRACTION)
    with np.errstate(divide='ignore',invalid='ignore'):
        prices=NUMERAIRE*np.log(p)
        r=np.where(active,np.diff(prices,axis=1),0.)
        move=prices[:,-1]-prices[:,0]
        gain=np.maximum(r,0.)
        drop=np.maximum(-r,0.)
        vol=np.sqrt(np.sum(r*r,axis=1))
        swing=np.max(prices,axis=1)-np.min(prices,axis=1)
        ascent=gain.sum(1);descent=drop.sum(1)
        x={'net log return percent':move,'absolute log return percent':abs(move),
            'root sum of squared returns':vol,'high low percent range':swing,
            'upside semivolatility':np.linalg.norm(gain,axis=1),
            'downside semivolatility':np.linalg.norm(drop,axis=1),
            'gross upward variation':ascent,'gross downward variation':descent,
            'largest increase':gain.max(1),'largest decrease':drop.max(1),
            'close minus high':prices[:,-1]-np.max(prices,axis=1),
            'close minus low':prices[:,-1]-np.min(prices,axis=1),
            'relative direction':move/(vol+1.e-6),'absolute net to gross':abs(move)/(ascent+descent+1.e-6)}
    return {k:np.where(present,v,np.nan)for k,v in x.items()},present


def prices(t):
    u=data(t);times=u['times'];enabled=u['source']!='support'
    for symbol in sorted(set(MARKET).union(additional())-set(REGULAR)):
        p,known=series(symbol,times)
        if not np.any(known):continue
        assert np.array_equal(known>0,np.isfinite(p))
        assert np.all((known==0)|(known<=times[:,None]+OFFSET-LAG))
        assert np.all((known==0)|(known>=times[:,None]+OFFSET-LAG-MAX_STALE))
        for minutes in WINDOWS:
            count=minutes*60//RESOLUTION+1
            a,b=p[:,-count:],known[:,-count:]
            fields,valid=from_prices(a,b)
            ok=enabled&valid
            basis='HistData '+symbol+' '+str(minutes)+' minutes'
            stamps=np.where(ok,b[:,-1],0)
            refs=np.array([digest([basis,int(times[i]),sha256(v.tobytes()+w.tobytes()).hexdigest()])
                   if ok[i]else ''for i,(v,w)in enumerate(zip(a,b,strict=True))])
            name=MARKET.get(symbol,symbol)
            yield document(MEASURE,symbol,name+' '+symbol,str(minutes)+' minutes before cutoff',
                     list(fields),np.where(ok[:,None],np.column_stack(list(fields.values())),np.nan),
                     stamps,refs,'quotes/'+symbol+'/'+str(minutes),count)


def word(text):
    return text.lower().replace('shwrs','showers').replace('frzng','freezing').replace('tstms','thunderstorms')


def summarize(doc,origin):
    """Use the printed valid time of each instantaneous field, not its issuing hour."""
    events=defaultdict(dict)
    for row in doc['spans']:
        end=row['end'];key=row['field'];s=row['token']
        if key in ('POP 12HR','QPF 12HR'):
            if not origin<=end-BOTH<end<=origin+SPAN:continue
            v=legend.number(s)
            if np.isfinite(v)and 0.<=v<=(100. if key=='POP 12HR'else 25.):
                events[key][end]=v
        elif origin<=end<origin+SPAN:
            if key in ASPECTS:v=legend.RAIN.get(s,np.nan)
            elif key in ('TEMP','RH','DEWPT'):v=legend.number(s)
            else:continue
            if np.isfinite(v):events[key][end]=v
    if len(events['TEMP'])<4:return {}
    q={}
    for name,unit in [('POP 12HR','precipitation probability percent'),('QPF 12HR','precipitation inches')]:
        v=list(events[name].values())
        if v:q[unit+' maximum']=max(v)
        if len(v)==2:q[unit+' sum over 24h']=sum(v)
    for k in ('TEMP','RH','DEWPT'):
        vals=list(events[k].values())
        if vals:
            q[word(k)+' minimum']=min(vals)
            q[word(k)+' maximum']=max(vals)
            q[word(k)+' mean']=float(np.mean(vals))
    for key in ASPECTS:
        part=word(key)
        v=list(events[key].values())
        q[part+' mentions']=len(v)
        q[part+' peak likelihood code']=max(v,default=0.)
        q[part+' sum of likelihood codes']=sum(v)
        # No assumption that a blank is a physical, measured zero.
        for name in ('QPF 12HR','POP 12HR'):
            for_dated_mention=[val for time,val in events[name].items()
                               if any(time-BOTH<=a<time for a in events[key])]
            q[part+' reported with '+name.lower()+' peak']=max(for_dated_mention,default=0.)
            if len(events[name])==2:
                q[part+' reported with '+name.lower()+' total']=sum(for_dated_mention)
    return q


def forecasts(t):
    u=data(t);holder=archive()
    for origin in sorted(set(locations(t))&set(holder['lookup'])):
        lookup=holder['lookup'][origin]
        values=[];at=[];receipts=[]
        for i,cut in enumerate(u['times']):
            keys=lookup.get(str(cut))
            d=holder['documents'][keys[1]]if keys and keys[1]and u['source'][i]!='support'else None
            x=summarize(d,int(cut))if d else {}
            values.append(x)
            at.append(d['ts']if x else 0);receipts.append(d['uid']if x else '')
        # Schema discovery uses solely the first training prefix.
        h,_=history(t,'fit')
        terms=sorted({w for i in h['ix']for w in values[i]})
        if not terms:continue
        cols=np.array([[x.get(w,np.nan)for w in terms]for x in values])
        yield document(CONTRACT,origin,origin+' point forecast matrix','first 24 h from decision',
                  terms,cols,np.array(at),np.array(receipts),'local/'+origin,1)


def complements(t):
    for j,row in enumerate(collection(t)):
        if row['kind']not in (DATES,POINT,AERO):continue
        vocab=row['vocab']
        x=row['current_peak'];duration=row['current_length']
        assert x.shape==duration.shape
        tokens=[p+' '+w for p in ['peak','duration']for w in vocab]
        typ=CALENDAR if row['kind']==DATES else BULLETIN
        axis='as published'if typ==CALENDAR else 'first 24 h from decision'
        yield document(typ,row['issuer'],row['kind'],axis,tokens,np.column_stack([x,duration]),
                       row['at'],row['refs'],'typed/'+str(j),row['cost'])


def release(t):
    yield from forecasts(t)
    yield from prices(t)
    yield from complements(t)


def gather(t):
    h,z=history(t,'fit');u=data(t);idx=h['ix']
    assert max(h['end'])<min(z['times'])
    meta=[];xx=[];at=[];refs=[];group=[];parents=[]
    for r in release(t):
        x=r.pop('x');time=r.pop('at');key=r.pop('receipt')
        live=(time>0)&(u['source']!='support')&np.isfinite(x).any(1)
        assert (time[live]<u['times'][live]).all()and (key[live]!='').all()
        if live[idx].sum()<MIN_READINGS:continue
        assert r['origin']not in parents;parents.append(r['origin'])
        cols=np.where(live[:,None],x,np.nan)
        keep=np.flatnonzero(np.isfinite(cols[idx]).sum(0)>=MIN_READINGS)
        if not len(keep):continue
        for k in ('terms','display'):r[k]=[r[k][i]for i in keep]
        xx.append(cols[:,keep]);group.extend([len(meta)]*len(keep))
        at.append(np.where(live,time,0));refs.append(np.where(live,key,''))
        meta.append(r)
    n=len(u['ids'])
    payload=dict(ids=u['ids'],group=np.array(group,int),x=np.column_stack(xx)if xx else np.empty((n,0)),
        at=np.column_stack(at)if at else np.empty((n,0),np.int64),
        receipt=np.column_stack(refs)if refs else np.empty((n,0),str))
    return meta,payload


def params():
    return dict(source=sha(Path(__file__)),clock=sha(SETUP),information=sha(BOOK),types=sha(TYPES),
          assumptions=[sha(EDITIONS),sha(OFFERS)],intervals=list(WINDOWS),fraction=FRACTION,
          market=[sha(venue(code))for code in sorted(MARKET)if code not in REGULAR],
          seed=SEED,seeds=list(SEEDS),resolution=RESOLUTION,min_count=MIN_READINGS,
          dependencies=[sha(Path(f.__file__))for f in
                    (value_tickbook,value_supplier,value_vintages,value_facets,value_assimilate)])


def build():
    tic=monotonic();cfg=params()
    if INVENTORY.exists():
        for t in TASKS:load(t)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        p=PORT/(t+'.json');q=p.with_suffix('.npz')
        if not p.exists():
            meta,r=gather(t)
            if not q.exists():save_npz(q,**r)
            else:
                with np.load(q,allow_pickle=False) as fd:
                    for k,v in r.items():np.testing.assert_equal(v,fd[k])
            publish(p,dict(cfg=cfg,meta=meta,file=sha(q)))
        info=read(p)
        assert info['cfg']==cfg and info['file']==sha(q)
        files[t]=sha(p)
        print(utc(),t,len(info['meta']),round(monotonic()-tic,2))
    publish(INVENTORY,dict(cfg=cfg,files=files,utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def load(t):
    f=read(INVENTORY);p=PORT/(t+'.json');m=read(p);q=p.with_suffix('.npz')
    assert f['cfg']==m['cfg']==params()and f['files'][t]==sha(p)and m['file']==sha(q)
    with np.load(q,allow_pickle=False)as fd:r=dict(fd)
    np.testing.assert_equal(r['ids'],data(t)['ids'])
    return m['meta'],r


def merge(t,inventory):
    meta=[];fields=defaultdict(list)
    for m,r in inventory:
        np.testing.assert_equal(r['ids'],data(t)['ids'])
        fields['group'].append(len(meta)+r['group'])
        for k in ['at','x','receipt']:fields[k].append(r[k])
        meta.extend(m)
    d={k:np.concatenate(v,axis=0 if k=='group'else 1)for k,v in fields.items()}
    assert d['x'].shape[1]==len(d['group'])==sum(len(r['terms'])for r in meta)
    return meta,dict(d,ids=data(t)['ids'])


if __name__=='__main__':
    ArgumentParser().parse_args()
    build()
