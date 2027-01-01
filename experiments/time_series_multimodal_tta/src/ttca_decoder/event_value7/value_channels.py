"""Per-return features from public records. Publication adapters have no access to outcomes or forecast errors."""
from value_data import (TASKS,SPEC,OUT,CACHE,Path,SEED,SEEDS,SETUP,data,sha,publish,read,save_npz,
           digest,monotonic,utc,Counter,DAY,defaultdict,np,table,ArgumentParser,lru_cache)
from value_bundles import frames,NOTE,GUIDANCE,WEATHER,QUOTE,PUBLIC
from value_bondlog import records,CODES,MAX_LAG,name
from value_announced import available,NOTE as ISSUED
from value_marketwire import mark
from value_windowfeed import exchanges,TERM
import value_bundles,value_bondlog,value_announced,value_windowfeed
import warnings

BASE=OUT/'discovery'/'passages'
ALERT='NWS new notice'
PRICES=('VIX9D','VIX3M')
DESCR={CODES[0]:'US Treasury yield curve slope, inversions and rate changes',
       CODES[1]:'Japanese Ministry of Finance government bond yield curve and rate changes',
       CODES[2]:'Japanese government bond auction bids and acceptance, historical table',
       CODES[3]:'US Treasury note and bond auction result, bid to cover and dealer participation',
       ALERT:'New local National Weather Service warning or watch issued, as initially printed',
       TERM:'Cboe S&P 500 VIX short and three month implied volatility term structure'}


def report(g,fields):
    """Fixed projections in publisher units. No inference of a direction or reward."""
    x=fields
    out={}
    with warnings.catch_warnings(),np.errstate(invalid='ignore',divide='ignore'):
        warnings.simplefilter('ignore',RuntimeWarning)
        if g==GUIDANCE:
            # P(type | precipitation) is not a probability of precipitation.
            q=(1.-x['snow']-x['ice']).clip(0.,1.)
            u=x['pop']*q
            for unit,series in [('any',x['pop']),('liquid',u),('solid',x['pop']*(1.-q))]:
                out[unit+' peak']=np.nanmax(series,1)
                out[unit+' early']=np.nanmean(series[:,:6],1)
                out[unit+' late']=np.nanmean(series[:,18:],1)
                out[unit+' expected hours']=np.nanmean(series,1)*series.shape[1]
            out['wet code hours']=np.nanmean(x['wet'],1)*24.
            out['wet liquid hours']=np.nanmean(x['wet']*q,1)*24.
            out['six hours peak']=np.nanmax(x['measurable'],1)
            out['six hours total']=np.nanmean(x['measurable'],1)*3.
            out['dew point separation']=np.nanmin(x['spread'],1)
            out['mean temperature']=np.nanmean(x['temp'],1)
            out['ceiling']=np.nanmin(x['ceiling'],1)
        elif g==QUOTE:
            for n in (1,6,12):
                r=x['move'][:,-n:];v=x['vol'][:,-n:]
                enough=np.isfinite(r).sum(1)*2>=n
                motion=np.where(enough,np.nansum(r,1),np.nan)
                vol=np.where(enough,np.sqrt(np.nansum(v**2,1)),np.nan)
                out[f'move{n}']=motion
                out[f'abs{n}']=abs(motion)
                out[f'vol{n}']=vol
                out[f'risk adjusted{n}']=motion/np.maximum(vol,1.e-5)
            out['peak gain']=np.nanmax(x['high'],1)
            out['peak loss']=np.nanmin(x['low'],1)
            out['shock balance']=out['peak gain']+out['peak loss']
            out['breadth']=np.nanmean(x['breadth'],1)
        elif g==WEATHER:
            for k,v in x.items():
                out[k+' recent']=np.nanmean(v[:,-3:],1)
                out[k+' trend']=out[k+' recent']-np.nanmean(v[:,:6],1)
        elif g==PUBLIC:
            out['value']=x['reading'][:,-1]
            out['age']=x['age'][:,-1]
            for n in (1,3,6):
                out['diff'+str(n)]=out['value']-x['reading'][:,-n-1]
                out['mean'+str(n)]=np.nanmean(x['reading'][:,-n:],1)
        else:raise KeyError(g)
    return out


def series(t):
    for (g,issuer,title),r in sorted(frames(t).items()):
        yield g,issuer,title,r['time'],r['keys'],report(g,r['x'])


@lru_cache(1)
def tenderbook():
    by=defaultdict(list)
    for label in ('issued','retrospective'):
        for row in records(label):by[row['code']].append(row)
    return by


def latest(rows,cut,age):
    rows=sorted(rows,key=lambda d:(d['ts'],d['key']))
    stamp=np.array([d['ts']for d in rows],int)
    ix=np.searchsorted(stamp,cut,side='left')-1
    return [rows[j]if j>=0 and cut[k]-stamp[j]<=age else None for k,j in enumerate(ix)]


def aggregate(code,items):
    if not any(items):return
    when=np.array([d['ts']if d else 0 for d in items],int)
    ids=np.array([d['key']if d else '' for d in items])
    fields=[(d.get('features')or d['measure'])if d else {} for d in items]
    x={k:np.array([f.get(k,np.nan)for f in fields],float)for k in sorted(set().union(*fields))}
    yield code,code,DESCR[code],when,ids,x


def announcements(t):
    u=data(t);cut=u['times']
    for code,rows in sorted(tenderbook().items()):
        age=DAY if 'tender'in code else MAX_LAG
        yield from aggregate(code,latest(rows,cut,age))
    alerts=available(t)
    if alerts:
        issued=[None]*len(cut)
        for i,events in alerts.items():
            e=events[-1]
            info=dict(warning=int(e['level']=='W'),watch=int(e['level']=='A'),
                flood=int(e['hazard']in ('FA','FF','FL')),convective=int(e['hazard']in ('SV','TO')),
                initial_span=(e['printed_end']-e['printed_start'])/DAY)
            issued[i]=dict(ts=e['at'],key=e['source'],measure=info)
        yield from aggregate(ALERT,issued)
    for label,rec in exchanges(t):
        if label!=TERM:continue
        at=rec['times'][:,1]
        keep=(at>0)&(at<cut)
        if not keep.any():continue
        x={str(k):v for k,v in zip(rec['terms'],rec['values'][:,1].T,strict=True)}
        ids=np.where(keep,np.char.add('VIX9D-VIX3M/',at.astype(str)),'')
        yield TERM,TERM,DESCR[TERM],np.where(keep,at,0),ids,x


def settings():
    return dict(programs=[sha(Path(m.__file__))for m in
             (value_bundles,value_bondlog,value_announced,value_windowfeed)]+[sha(Path(__file__))],
           inputs=[sha(k)for k in (SETUP,NOTE,name('issued'),name('retrospective'),ISSUED,*(mark(k)for k in PRICES))],
           seed=SEED)


def make(t):
    z=data(t)
    groups=[];out={};rows=[]
    for g,issuer,title,ts,ids,fields in (*series(t),*announcements(t)):
        active=(ts>0)&(z['source']!='support')
        if not active.any():continue
        assert np.all(ts[active]<z['times'][active])and np.all(ids[active]!='')
        key=str(len(groups))
        groups.append([g,issuer,title])
        x=np.stack(list(fields.values()),1).astype(float)
        assert not np.isinf(x).any()
        x[~active]=np.nan
        out.update({key+'x':x,key+'terms':list(fields),key+'time':np.where(active,ts,0),
                    key+'ref':np.where(active,ids,'')})
        rows.append(dict(task=t,family=g,issuer=issuer,name=title,reports=int(active.sum()),
                     unique=int(len(set(ids[active]))),columns=len(fields)))
    return dict(groups=groups,ids=z['ids'],**out),rows


def store():
    begin=monotonic();spec=settings();path=BASE/'complete.json'
    if path.exists():
        assert read(path)['spec']==spec
        for t in TASKS:shelf(t)
        return
    assert not (OUT/'frozen.json').exists()
    files={};summary=[]
    for t in TASKS:
        dest=BASE/(t+'.npz')
        data_,rows=make(t)
        if dest.exists():
            with np.load(dest,allow_pickle=False)as source:
                for k,v in data_.items():np.testing.assert_array_equal(source[k],v)
        else:save_npz(dest,**data_)
        print(utc(),t,len(rows),sum(row['reports']for row in rows))
        files[t]=sha(dest)
        summary.extend(rows)
    publish(path,dict(spec=spec,files=files,n=table(BASE/'catalogue.csv',summary),
              utc=utc(),seconds=monotonic()-begin))


@lru_cache(7)
def shelf(t):
    path=BASE/(t+'.npz')
    meta=read(BASE/'complete.json')
    assert meta['spec']==settings() and meta['files'][t]==sha(path)
    out={}
    with np.load(path,allow_pickle=False)as source:
        np.testing.assert_array_equal(source['ids'],data(t)['ids'])
        for j,key in enumerate(source['groups'].tolist()):
            out[tuple(key)]={k:source[str(j)+k]for k in ('x','terms','time','ref')}
    return out


if __name__=='__main__':
    ArgumentParser().parse_args()
    store()
