"""Publish ordered sets of current and earlier fields. Changes share issuer, semantics and forecast horizon."""
from value_data import (SEED,SEEDS,SETUP,OUT,TASKS,PARTS,SPEC,data,positions,read,sha,publish,Path,digest,
                        np,save_npz,lru_cache,monotonic,utc,Counter,defaultdict,ArgumentParser,DAY,training)
from value_vintages import MARK,snapshots,archive,UNITS,LABELS,REGIONS
from value_archive import locations
from value_panel import batch
import value_vintages
import registry
import warnings

CONTROL=OUT/'catalogue/updates'
EDITION='forecast update'
CURRENT='new'
BEFORE='old'
REVISION='revision'
PAIR='paired'
CHANNELS=(CURRENT,BEFORE,REVISION,PAIR)
# Source metadata. The estimator is blind to task and publication labels.
NAMES={'Surface station observations':('rain or drizzle','rain log amount','dew point spread',
             'temperature F','pressure','visibility','low clouds','snow','wind','north wind','east wind'),
       'Aviation forecast bulletin':('rain','moderate rain','showers','thunder','vicinity','temporary rain',
               'rain probability','low ceiling','coverage'),
       'District forecast clauses':('precipitation probability','wet','snow'),
       'Previous GFS 12Z outlook':('precipitation chance','amount category','rain probability','temperature F',
          'dew point spread','ceiling','visibility','thunder','wind','north wind','east wind','12 h precipitation',
          'snow','ice','cloud cover','low visibility')}
QUOTES=('return after Tokyo close','return from NY open','last hour','realized volatility','intraday range',
         'age','position within range')
INFO={'USD JPY intraday quotes':QUOTES,'Tokyo index intraday quotes':(*QUOTES,'net over local close','basis'),
     'US index intraday quotes':QUOTES,
     'Option volatility indices':tuple(x+' '+key for x in ('VVIX','SKEW','VIX','VXN','RVX') for key in ('log level','log change')),
     'ETF volume and trading ranges':tuple(code+' '+v for v in ('range','log volume ratio','close position')
                              for code in ('EWJ','DXJ','FXY','HEWJ','QQQ','RSP','HYG','IWM','XLK')),
     'US breadth and sector moves':tuple(code+' '+v for v in ('spread','intraday')
                              for code in ('QQQ','RSP','HYG','IWM','XLK'))+('breadth','breadth intraday'),
     'Patient age distribution':tuple('age '+str(j)+' '+v for v in ('share','three week change')for j in (0,1,3,4,5))}
EXACT={'ETF volume and trading ranges','US breadth and sector moves'}


def point_updates(t):
    z=data(t)
    regions=set(locations(t))&set(REGIONS)
    if not regions:return
    assert len(regions)==1
    region=next(iter(regions))
    obj=archive()
    records=[];traces=[];editions=[];times=[]
    for i,(clock,origin)in enumerate(zip(z['times'],z['source'],strict=True)):
        block= snapshots(region,int(clock)) if origin!='support' else None
        at=prior=0
        before,latest={},{}
        uid=('', '')
        if block:
            uid,new_,old_,difference=block
            d=obj['documents'][uid[1]]
            at=d['ts']
            prior=obj['documents'][uid[0]]['ts']if uid[0]else 0
            assert 0<=prior<at<clock
            # A station forecasts several lead hours. A blank type is "not mentioned" rather
            # than an observed zero. Preserve missing values when there is no quantitative reading.
            for src,dest in [(new_,latest),(old_,before)]:
                for (k,slot),v in src.items():
                    dest[(k,slot)]=v
                for k in [*value_vintages.table.LIQUID,*value_vintages.table.FROZEN]:
                    for slot in range(0,24,3):
                        if ('TEMP',slot) in src:dest.setdefault((k+' mentioned',slot),float((k,slot)in src))
            for k,v in difference.items():assert latest[k]-before[k]==v
        times.append((prior,at));records.append((before,latest));traces.append(uid)
    # Vocabulary is the publisher's printed schema. No decision/target labels or future vocabulary selection.
    schema=sorted([(k,j)for k in value_vintages.table.FIELDS for j in
          ((12,24)if k.endswith('12HR')else range(0,24,3))]+
          [(k+' mentioned',j)for k in [*value_vintages.table.LIQUID,*value_vintages.table.FROZEN]for j in range(0,24,3)])
    assert len(set(schema))==len(schema)
    text=[UNITS.get(k,LABELS.get(k,k.lower()))+' '+str(j)+'h'for k,j in schema]
    if len(set(text))!=len(text):
        text=[k.lower()+' '+str(j)+'h'for k,j in schema]
    x=np.array([[[d.get(f,np.nan) for f in schema]for d in pair]for pair in records])
    yield EDITION,dict(terms=text,values=x,times=np.array(times),traces=np.asarray(traces))


def other_updates(t):
    # Sensitivity branch only. A registry timestamp is a conservative upper bound on availability.
    z=data(t);ts=z['times'];feeds,clocks,days=registry.library(False)
    region=set(locations(t))&set(REGIONS)
    area=next(iter(region))if region else ''
    country=REGIONS.get(area,'')
    inventory={f.name:f for f in feeds}
    path=registry.path(t,False)
    info=registry.meta(t,False)
    assert info['endpoint_labels'] is False
    dates=days[t][:len(ts)]
    def fields(key):
        f=inventory[key]
        a,v=registry.align(f,ts,dates)
        valid=(v==ts)&(v>0)
        a[~valid]=np.nan
        assert np.all(v<=ts)
        return a,np.where(valid,v,0)
    for name in inventory:
        alias=name.removeprefix(country+' ') if country else name
        if name in z['fields']:continue
        if alias in NAMES:
            labels=[key+' '+s for key in ('mean','max','min')for s in NAMES[alias]]
        elif alias in INFO:labels=list(INFO[alias])
        else:continue
        values,arrival=fields(name)
        if not np.isfinite(values).any():continue
        assert values.shape[1]==len(labels)
        previous=np.searchsorted(ts,ts,side='left')-1
        if alias=='Previous GFS 12Z outlook':
            # Only the issue-to-issue change of the SAME location, instrument and valid period.
            key=country+' GFS 18Z station outlook'
            if key not in z['fields']:continue
            first,prior=values,arrival
            values,arrival=fields(key)
            alias='within-day forecast revision'
        else:
            if alias in EXACT:
                # Close-dependent releases require a FULL extra trading session.
                values,arrival=lag(values,arrival,previous)
            first,prior=lag(values,arrival,previous)
        timing=np.column_stack([prior,arrival])
        assert np.all(timing<=ts[:,None])
        records=np.stack((first,values),axis=1)
        keys=np.stack((prior,arrival),axis=1).astype(str)
        yield alias,dict(terms=labels,values=records,times=timing,traces=keys)


def lag(values,times,previous):
    ok=previous>=0
    j=previous.clip(min=0)
    return np.where(ok[:,None],values[j],np.nan),np.where(ok,times[j],0)


def note():return CONTROL/'complete.json'


def design():
    return dict(code=sha(Path(__file__)),publisher=sha(MARK),seed=SEED,
      registry=sha(Path(registry.__file__)),background=sha(SETUP),
      sources=[sha(registry.path(t,False).with_suffix('.json'))for t in TASKS])


def make():
    tic=monotonic()
    config=design()
    if note().exists():
        assert read(note())['spec']==config
        return
    assert not (OUT/'frozen.json').exists()
    manifest={};counts=[]
    for t in TASKS:
        z=data(t)
        blocks={};gates={}
        for name,d in [*point_updates(t),*other_updates(t)]:
            assert name not in blocks and len(d['terms'])==d['values'].shape[2]
            assert len(set(d['terms']))==len(d['terms'])
            same=np.all(np.isfinite(d['values']),axis=1)
            assert (d['times']<=z['times'][:,None]).all()
            assert np.all((d['times']>0).all(1)|~same.any(1))
            valid=same.any(1)
            changed=((np.abs(d['values'][:,0]-d['values'][:,1])>1.e-10)&same).any(1)
            counts.append(dict(task=t,series=name,valid=int(valid.sum()),updates=int(changed.sum())))
            p=CONTROL/t/(str(len(blocks))+'.npz')
            args=dict(ids=z['ids'],**d)
            if p.exists():
                with np.load(p,allow_pickle=False)as old:
                    for k,v in args.items():np.testing.assert_array_equal(old[k],v)
                sig=sha(p)
            else:sig=save_npz(p,**args)
            blocks[name]=dict(file=p.name,sha=sig)
            gates[name]=int(changed.sum())
        print(utc(),t,gates)
        manifest[t]=blocks
    publish(note(),dict(spec=config,tasks=manifest,count=counts,seconds=monotonic()-tic,utc=utc()))


@lru_cache(60)
def records(t,kind):
    manifest=read(note())
    assert manifest['spec']==design()
    ref=manifest['tasks'][t].get(kind)
    if not ref:return None
    path=CONTROL/t/ref['file']
    assert sha(path)==ref['sha']
    with np.load(path,allow_pickle=False)as obj:
        d=dict(obj)
    np.testing.assert_array_equal(d['ids'],data(t)['ids'])
    return d


def reports(t):return tuple(read(note())['tasks'][t])


if __name__=='__main__':make()
