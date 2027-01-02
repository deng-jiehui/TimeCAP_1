"""Extend the same chronological index with records for types of questions that actually went unanswered."""
from value_pricewire import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,BASE,ARCHIVE,DAY,START,INDEX,COLUMNS,stack,listings)
import value_pricewire as old
import value_cellmotion as echo
import value_clockfacts as tick
import value_sgxsession as term
import value_confrequests as conf
import value_confarchive as fed
from collections import Counter
import re

RADAR='radar'
FUTURE='future'
SETTLED='settled'
CONFERENCE='conference'
SPEECH='remarks'
EXT=(RADAR,FUTURE,SETTLED,CONFERENCE,SPEECH)
DEPOT=BASE/'supplements'
DATA=ARCHIVE/'supplements'
SEAL=DEPOT/'archive.json'
METRICS=('share of new vocabulary','share of words using new vocabulary','total variation of word frequencies')
VOCAB=re.compile(r"[a-z]+(?:'[a-z]+)?")
KEYS=('term','origin','description','metric','type_')


def arrange(key,origin,name,kind,field,x,row,other,at,bill):
    x=np.array(x,float)
    ok=np.isfinite(x)
    def fill(y):
        if np.ndim(y)==1:y=np.asarray(y)[:,None]
        return np.where(ok,y,0).astype(int)
    assert len(field)==x.shape[1]and x.ndim==2
    return dict(key=key,origin=origin,name=name,kind=kind,field=field,x=x,
             row=fill(row),other=fill(other),when=fill(at),bill=fill(bill))


def align(times,source):
    assert np.all(np.diff(source)>0)
    j=np.minimum(source.searchsorted(times),len(source)-1)
    return np.nonzero(source[j]==times)[0],j[source[j]==times]


def echoes(t,times):
    for region in sorted(set(echo.REGIONS)&set(echo.locations(t))):
        site=echo.REGIONS[region];s=list(echo.SITES).index(site)
        path=echo.receipt(echo.CLOCKS)
        # Validate all historical versions, including both mosaic times.
        origin=echo.parent();cell=echo.load()
        np.testing.assert_equal(origin,cell['times'])
        i,j=align(times,origin)
        with np.load(path.with_suffix('.npz'),allow_pickle=False)as f:
            names=list(map(str,f['terms']));values=f['values'][j,s]
        assert echo.CLOCKS==(30,150)
        now,old_=values[:,0],values[:,1]
        motion=cell['values'][j,s,0]
        met=[*names,*('two-hour change in '+v for v in names),
             *('two-hour echo '+v for v in echo.NAMES[3:-1])]
        delta=np.column_stack([now,now-old_,motion[:,3:-1]])
        a=np.full((len(times),len(met)),np.nan);a[i]=delta
        no=np.zeros_like(a,int);second=no.copy();at=no.copy()
        no[i]=origin[j,None]-echo.CLOCKS[0]*60
        second[i,len(names):]=origin[j,None]-echo.CLOCKS[1]*60
        at[i]=cell['known'][j,None]
        # An echo does not identify the precipitation phase at the ground.
        yield arrange('N0R',site+' IEM radar reflectivity mosaic',
             'radar echo extent and change, latest scan 30 minutes before cutoff',RADAR,
             met,a,no,second,at,1+(second>0))


def contracts(times):
    d=tick.raw()
    i,j=align(times,d['times'])
    if not len(i):return
    for key,product in tick.FUTURES.items():
        fields=[];vals=[];costs=[];dates=[]
        for section in tick.CUTS:
            k='0_'+section+'_'+key
            for f,m in enumerate(tick.METRICS[:3]):
                fields.append(tick.INTRO[section]+' '+tick.DESC[m])
                vals.append(d[k][j,f]);costs.append(d[k+'_n'][j]);dates.append(d[k+'_at'][j])
        x=np.full((len(times),len(vals)),np.nan)
        w=np.zeros_like(x,int);bill=w.copy();ids=w.copy()
        x[i]=np.stack(vals,axis=1);bill[i]=np.stack(costs,axis=1)
        w[i]=np.stack(dates,axis=1);ids[i]=j[:,None]+1
        assert np.all(w[i]<times[i,None])
        yield arrange(key,key+' '+product+' futures','buffered intraday price and trading volume',
              FUTURE,fields,x,ids,0,w,bill)


def settlements(times):
    # A delayed close is explicitly different from a real-time price, even for the exact contract.
    records=term.sessions()
    if max(times)<=records[0]['time']:return
    a=np.full((len(times),5),np.nan)
    when=np.zeros(len(times),int);row=when.copy();other=when.copy()
    for i,time in enumerate(times):
        p=term.match(records,int(time),0,int(times[i-1])if i else 0)
        if not p:continue
        r=term.features(p,time)
        a[i]=r['return']+r['trading']+r['positions']
        when[i]=p['time'];row[i]=p['last'];other[i]=p['first']
    yield arrange('NK',term.PRODUCT,'published SGX daily report, delayed until following business day',
         SETTLED,['change in settlement','open to close move','session price range',
                  'log volume change','log open interest change'],a,row,other,when,2)


def difference(current,prior):
    a,b=[Counter(VOCAB.findall(u.lower()))for u in (current,prior)]
    ca,cb=sum(a.values()),sum(b.values())
    if not ca or not cb:raise ValueError('empty statement')
    return [len(a.keys()-b.keys())/len(a),sum(a[k]for k in a.keys()-b.keys())/ca,
        .5*sum(abs(a[k]/ca-b[k]/cb)for k in a.keys()|b.keys())]


def documents(kind):
    if kind==CONFERENCE:
        return fed.catalog(),lambda j:'\n'.join(fed.transcript(j))
    assert kind==SPEECH
    def body(i):return conf.editions()[conf.remarks()[i]['ref']]['body']
    return conf.remarks(),body


def texts(times):
    for key,name in ((CONFERENCE,'Chair Powell press conference final transcript'),
                    (SPEECH,'Chair Powell prepared speech text, not a transcript')):
        rows,body=documents(key)
        if max(times)<=min(r['at']for r in rows):continue
        v=np.full((len(times),len(METRICS)),np.nan)
        at=np.zeros(len(times),int);current=at.copy();previous=at.copy()
        # Count a new document once. It cannot earn dozens of observations by remaining on a website.
        for i,cut in enumerate(times):
            visible=sorted((r['held'],j)for j,r in enumerate(rows)if r['at']<cut)
            if len(visible)<2:continue
            old_,j=visible[-2][1],visible[-1][1]
            if (i and rows[j]['at']<times[i-1])or cut-rows[j]['at']>7*DAY:continue
            v[i]=difference(body(j),body(old_))
            current[i],previous[i]=j+1,old_+1
            at[i]=max(rows[j]['at'],rows[old_]['at'])
        yield arrange('Fed_'+key,'US Federal Reserve '+name,'new edition against preceding visible document',
              key,METRICS,v,current,previous,at,2)


def add(t):
    a=old.listings(t);times=a['time']
    parts=[*echoes(t,times),*contracts(times),*settlements(times),*texts(times)]
    if not parts:raise ValueError('missing supplementary archive')
    b=stack(times,parts)
    assert set(a['key']).isdisjoint(b['key'])
    c=dict(time=times,issuer=np.r_[a['issuer'],b['issuer']+a['issuer'].max()+1])
    c.update({k:np.r_[a[k],b[k]]for k in INDEX})
    for k in COLUMNS:c[k]=np.column_stack((a[k],b[k]))
    c['inserted']=np.isin(c['kind'],EXT)
    for k in COLUMNS:np.testing.assert_equal(c[k][:,~c['inserted']],a[k])
    assert np.all(c['when']<times[:,None])
    return c


def spec():
    parents=(old,echo,tick,term,conf,fed)
    upstream=(START,echo.NOTE,echo.receipt(echo.CLOCKS),tick.FACT,term.SUMMARY,conf.INDEX,fed.TRANSCRIPTS)
    return dict(seed=SEED,seeds=list(SEEDS),script=sha(Path(__file__)),parents=[sha(Path(v.__file__))for v in parents],
             inputs=[sha(k)for k in upstream],extensions=list(EXT))


def path(t):return DATA/(t+'.npz')


@lru_cache(1)
def build():
    cfg=spec();tic=monotonic()
    if not SEAL.exists():
        assert not (OUT/'frozen.json').exists()
        rows=[];files={}
        for t in TASKS:
            p=path(t);f=DEPOT/(t+'.json')
            if not f.exists():
                d=add(t);r=[]
                for tag in EXT:
                    a=d['kind']==tag
                    if not a.any():continue
                    ok=np.isfinite(d['x'][:,a])
                    r.append(dict(task=t,record=tag,fields=int(a.sum()),calendars=int(ok.any(1).sum()),
                                 n=int(ok.sum()),references=len(set(d['row'][:,a][ok])),
                                 earliest_margin=int((d['time'][:,None]-d['when'][:,a])[ok].min())if ok.any()else -1))
                write_file(p,d)
                publish(f,dict(task=t,cfg=cfg,rows=r,sha=sha(p)))
            v=read(f);assert v['task']==t and v['cfg']==cfg and v['sha']==sha(p)
            rows+=v['rows'];files[t]=sha(f)
        publish(SEAL,dict(cfg=cfg,files=files,table=table(SEAL.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))
    d=read(SEAL)
    assert d['cfg']==cfg and d['table']==sha(SEAL.with_suffix('.csv'))
    return d


@lru_cache(7)
def archive(t):
    d=build();f=DEPOT/(t+'.json');p=path(t)
    assert d['files'][t]==sha(f)and read(f)['sha']==sha(p)
    with np.load(p,allow_pickle=False)as z:return dict(z)


if __name__=='__main__':
    ArgumentParser().parse_args();print(utc(),build()['seconds'])
    print(SEAL.with_suffix('.csv').read_text())
