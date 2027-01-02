"""A common, dated collection of complete multi-location snapshots. Matching by task time alone is unsafe."""
from value_zoneeditions import (SEED,SEEDS,SETUP,TASKS,np,OUT,CACHE,Path,read,sha,publish,table,utc,
    monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,data,save,HEADERS,OFFICES,
    HOUR,BUFFER,DELAY,NAME,timing,intervals,amount,timestamp,signature,pfm,SCALE,KINDS,LABELS,LEVELS)
from value_incrementbook import write_file
from value_matrix import PIL
from value_pointshelf import catalog as points
from value_zoneeditions import catalog as areas
import value_zoneeditions as zones
import value_pointshelf as stations
import json

OUTPUT=OUT/'parallel_readings'
PRIVATE=CACHE/'parallel_readings'
FACTOR=DAY//(3*HOUR)
WINDOW=12*HOUR
POINT='PFM'
AREA='AFM'
COVERAGE=(0,HOUR)
FIELDS=('peak rain or rain shower category','mean rain or rain shower category',
        'share of snapshots with rain or showers','peak thunderstorm category',
        'peak snow ice or freezing rain category','peak drizzle or sprinkles category',
        'lowest temperature F','highest temperature F','minimum temperature minus dewpoint F',
        'highest relative humidity percent','mean cloud cover category','highest wind speed mph',
        'later minus earlier rain category mean','later minus earlier relative humidity mean',
        'later minus earlier temperature mean F')
TOTALS=('peak fully enclosed twelve hour precipitation probability percent',
        'largest fully enclosed twelve hour QPF lower end inches',
        'largest fully enclosed twelve hour QPF upper end inches')
QUANTITIES=FIELDS+TOTALS
TYPES=(('RAIN','RAIN SHWRS'),('TSTMS',),
       ('SNOW','SNOWSHWRS','SNOW SHWRS','FLURRIES','FRZNG RAIN','FRZNG DRZL','FRZG RAIN','FRZG DRZL','SLEET'),
       ('DRIZZLE','SPRINKLES'))


def condition(row,keys):
    v=[row[k]for k in keys if k in row]
    if any(w not in LEVELS for w in v):return np.nan
    return max([0]+[LEVELS[w]for w in v])


def numeric(v):
    try:return float(v)
    except (TypeError,ValueError):return np.nan


def summaries(a):
    def trend(b):return b[len(b)//2:].mean()-b[:len(b)//2].mean()
    w=np.array([[condition(x,k)for k in TYPES]for x in a])
    r,t,s,d=w.T
    y=np.array([[numeric(x.get(k))for k in ('TEMP','DEWPT','RH','WIND SPD')]for x in a])
    temp,dew,rh,wind=y.T
    sky=np.array([pfm.CLOUD.get(x.get('CLOUDS'),np.nan)for x in a])
    return [r.max(),r.mean(),(r>0).mean()if np.isfinite(r).all()else np.nan,
            t.max(),s.max(),d.max(),temp.min(),temp.max(),(temp-dew).min(),rh.max(),sky.mean(),
            wind.max(),trend(r),trend(rh),trend(temp)]


def coverage(v,start,end):
    """Require complete 3-hour columns for instantaneous quantities and full 12-hour intervals for totals."""
    assert end-start==DAY
    valid=[(t,r)for t,r in v['points']if start<=t<end]
    out=np.full(len(QUANTITIES),np.nan)
    mask=np.zeros(len(out),np.int64)
    if len(valid)==FACTOR and all(b[0]-a[0]==3*HOUR for a,b in zip(valid,valid[1:])):
        out[:len(FIELDS)]=summaries([r for t,r in valid])
        assert (valid[0][0]-start)%HOUR==0
        mask[:len(FIELDS)]=sum(1<<int((t-start)//HOUR)for t,r in valid)
    periods=[(a,b,w)for a,b,w in v['periods']if start<=a and b<=end and b-a==WINDOW]
    if periods:
        ends=[b for a,b,w in periods]
        assert len(ends)==len(set(ends))and all((b-start)%HOUR==0 for b in ends)
        q=[amount(w.get(SCALE[1],''))for a,b,w in periods]
        p=[amount(w.get(SCALE[0],''))for a,b,w in periods]
        if all(x is not None for x in q):out[-2:]=np.max(q,axis=0)
        if all(x is not None for x in p):out[-3]=max(x[0]for x in p)
        mask[-3:]=sum(1<<int((b-start)//HOUR)for b in ends)
    mask[~np.isfinite(out)]=0
    return out,mask


@lru_cache(7)
def clock(t):
    v=data(t)
    keep=v['source']!='support'
    d={k:v[k][keep]for k in ('ids','start','end','times','stage')}
    assert np.all(d['times']<=d['start'])and np.all(d['start']<d['end'])
    assert len(d['ids'])==len(set(d['ids'].tolist()))
    return d


def choices(d,stamps,lag):
    pos=stamps.searchsorted(d['times']-lag)-1
    when=stamps[np.maximum(pos,0)]+lag
    return np.where((pos>=0)&(when<d['times'])&(d['times']-when<=DAY),pos,-1)


def tag(t,s):
    assert t in PIL and s in (POINT,AREA)
    return s+PIL[t][-3:]


def clean_key(v,station):
    return v['station']if station else v['code']


def shortlist(times):
    deadlines=np.unique(np.concatenate([times-lag for lag in COVERAGE]))
    winner={};counts=Counter()
    def keep(stamp,groups):
        j=int(deadlines.searchsorted(stamp,side='right'))
        while j<len(deadlines)and deadlines[j]-stamp<=DAY:
            previous=winner.get(j,0)
            if stamp>previous:
                winner[j]=stamp;counts[stamp]+=1
                if previous:
                    counts[previous]-=1
                    if not counts[previous]:groups.pop(previous,None)
            j+=1
        return counts[stamp]>0
    return keep


def collect(t,s):
    office=PIL[t][-3:]
    raw=points(tag(t,s))if s==POINT else areas(office)
    d=clock(t)
    last=int(max(d['times']))
    # Do not compress the offset between two different hourly target windows with the same cutoff.
    groups={};titles={}
    keep=shortlist(d['times'])
    spent=Counter()
    for v in raw:
        spent['blocks']+=1
        if v['available']>=last:continue
        stamp=v['available'];key=clean_key(v,s==POINT)
        if not keep(stamp,groups):continue
        # An archive correction can share a minute. Refuse a query about a simultaneously ambiguous place.
        if stamp not in groups:groups[stamp]={}
        before=groups[stamp]
        if key in before:
            if before[key]is None or before[key]['hash']!=v['hash']:
                before[key]=None;spent['ambiguous']+=1
            continue
        before[key]={k:v[k]for k in ('points','periods','issued','received','raw','url','hash','station')}
    for stamp,g in sorted(groups.items()):
        for key,info in g.items():
            if info is not None:titles.setdefault(key,(stamp,info['station']))
    return groups,titles,spent


def selected(t,s,groups,titles,delay):
    d=clock(t)
    start,end,cut=(d[k]for k in ('start','end','times'))
    fit_end=int(min(d['times'][d['stage']=='cal']))
    times=np.array(sorted(groups),np.int64)
    # Index only subjects truly published before calibration. A later rename cannot create an earlier entity.
    names=sorted(k for k,r in titles.items()if r[0]<fit_end)
    labels=[titles[j][1]for j in names]
    anchor=HEADERS[PIL[t][-3:]][0]if s==AREA else pfm.SITE[t]
    central=np.array([k==anchor for k in names],bool)
    idx=choices(d,times,delay)if len(times)else np.full(len(cut),-1)
    n,m,k=len(cut),len(names),len(QUANTITIES)
    x=np.full((n,m,k),np.nan)
    mask=np.zeros((n,m,k),np.int64);when=np.zeros((n,m),np.int64)
    evidence=np.zeros((n,m),np.int64)
    trace=[];used=set()
    lookup={v:i for i,v in enumerate(names)}
    for i in np.flatnonzero(idx>=0):
        tm=int(times[idx[i]])
        for name,b in groups[tm].items():
            if name not in lookup or b is None:continue
            j=lookup[name]
            x[i,j],mask[i,j]=coverage(b,int(start[i]),int(end[i]))
            if not np.any(mask[i,j]):continue
            assert b['issued']+BUFFER==tm and b['received']<=b['issued']
            when[i,j]=tm+delay
            used.add(b['raw'])
            trace.append(dict(sample=int(i),unit=name,published=tm,source=b['raw'],region=b['hash'],url=b['url']))
            evidence[i,j]=len(trace)
    assert np.all(when<cut[:,None])and np.array_equal(np.isfinite(x),mask>0)
    assert np.array_equal(evidence>0,np.any(mask>0,axis=-1))
    out=dict(ids=d['ids'],times=cut,start=start,end=end,keys=np.asarray(names,str),names=np.asarray(labels,str),
        central=central,first=np.array([titles[j][0]for j in names],np.int64),quantity=list(QUANTITIES),
        x=x,span=mask,when=when,evidence=evidence)
    row=dict(task=t,service=tag(t,s),delay=delay,subjects=m,focus=int(central.sum()),n=n,documents=len(used),
           point_readings=int(np.sum(mask[:,:,0]>0)),periods=int(np.sum(mask[:,:,-3]>0)),
           any_issue=int((evidence>0).any(1).sum()),all_complete=int((np.isfinite(x).all(2)).any(1).sum()),
           focus_complete=int((np.isfinite(x[:,central]).all(2)).any(1).sum()))
    return out,row,trace


def paths(k):
    return OUTPUT/(k+'.json'),PRIVATE/(k+'.npz'),PRIVATE/(k+'.json.gz')


def digest_cfg(s):
    if s==AREA:
        anchor=sha(zones.DONE);content=sha(zones.NOTE)
    else:
        anchor=sha(stations.INDEX);content=sha(stations.VERSION)
    return dict(algorithm=sha(Path(__file__)),seed=SEED,snapshots=FACTOR,horizon=DAY,max_age=DAY,
            lags=list(COVERAGE),fields=list(QUANTITIES),type=s,latest=anchor,source=content,clock=sha(SETUP),
            deps=[sha(Path(m.__file__))for m in (zones,stations,pfm)])


def save_data(key,cfg,x,rows):
    note,p,receipt=paths(key)
    write_file(p,x)
    raw=json.dumps(rows,allow_nan=False,separators=(',',':'),sort_keys=True).encode()
    save(receipt,zones.gzip.compress(raw,compresslevel=3,mtime=0))
    return dict(cfg=cfg,content=sha(p),receipts=sha(receipt),n=len(rows))


def load(key,cfg):
    f,p,e=paths(key);v=read(f)
    assert v['cfg']==cfg and sha(p)==v['content']and sha(e)==v['receipts']
    with np.load(p,allow_pickle=False)as a:
        x=dict(a)
    assert x['evidence'].max(initial=0)<=v['n']
    assert np.array_equal((x['span']>0),np.isfinite(x['x']))
    return x


def marker(s):return OUTPUT/('complete_'+s+'.json')


def make(s):
    now=monotonic()
    cfg=digest_cfg(s);files={};stats=[]
    if s==POINT:stations.verified()
    else:zones.verified();assert read(zones.DONE)['cfg']==zones.config()
    for t in PIL:
        k=tag(t,s);missing=any(not paths(k+str(lag))[0].exists()for lag in COVERAGE)
        if missing:groups,titles,counts=collect(t,s)
        for lag in COVERAGE:
            name=k+str(lag);note,p,e=paths(name)
            if not note.exists():
                x,row,trace=selected(t,s,groups,titles,lag)
                r=save_data(name,cfg,x,trace)
                publish(note,dict(r,stats=row,details=dict(counts)))
            m=read(note)
            assert m['cfg']==cfg and m['content']==sha(p)and m['receipts']==sha(e)
            stats.append(m['stats']);files[name]=sha(note)
            print(utc(),m['stats'],flush=True)
        if missing:del groups,titles
    f=marker(s)
    if not f.exists():
        publish(f,dict(cfg=cfg,files=files,table=table(f.with_suffix('.csv'),stats),utc=utc(),seconds=monotonic()-now))
    m=read(f)
    assert m['files']==files and m['cfg']==cfg and m['table']==sha(f.with_suffix('.csv'))
    return m


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('service',choices=[POINT,AREA]);make(p.parse_args().service)
