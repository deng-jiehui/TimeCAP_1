"""An as-of interface to additional *events*, separate from the routine features. No labels or predictions."""
from value_data import (TASKS,OUT,SETUP,CACHE,Path,DAY,data,read,np,sha,utc,digest,publish,monotonic,
        save_npz,ArgumentParser,lru_cache,Counter,defaultdict)
from value_archive import locations
from value_raster import receipt,SITES,REGIONS,CLOCKS
from value_marketwire import MARKETS,VOLATILITY,instrument,mark
from value_vintages import archive,MARK,shift,table
from value_updates import records,EDITION,note
import value_marketwire,value_raster,value_vintages

ROOT=OUT/'archive/dated_fields'
POINT='point forecast, printed target day'
CUT='point forecast, origin day'
MAP='regional reflectivity'
DRIFT='regional reflectivity track'
TERM='nine day versus three month implied risk'
TYPES=('releases','transport')
LIQUID=table.LIQUID
SOLIDS=table.FROZEN
VALUES=('POP 12HR','QPF 12HR','RH','TEMP','DEWPT','WIND SPD','CLOUDS')
SECTORS=(('liquid',LIQUID),('frozen',SOLIDS))


def describe(values):
    # A blank weather group means no printed mention. It never substitutes for a measured zero.
    x={}
    for key in VALUES:
        cols=[v for (name,h),v in values.items()if name==key]
        x[key+' mean']=np.mean(cols)if cols else np.nan
        x[key+' max']=max(cols,default=np.nan)
    for name,fields in SECTORS:
        z=[v for (key,h),v in values.items()if key in fields]
        if any(k=='TEMP'for k,j in values):
            x[name+' mentions']=float(len(z))
            x[name+' reported intensity']=max(z,default=0.)
        else:
            x[name+' mentions']=np.nan
            x[name+' reported intensity']=np.nan
    return x


def from_issue(obj,region,cut,start):
    pair=obj['lookup'].get(region,{}).get(str(cut))
    assert start>=cut
    if pair is None or pair[1]is None:
        return (0,0),[describe({})]*2,('','')
    a,b=[obj['documents'].get(k)for k in pair]
    assert b['region']==region and b['ts']<cut
    if a:assert a['region']==region and a['ts']<b['ts'] and a['ts']<cut-value_vintages.LEAD
    new,old,_=shift(b,a,start)
    return (a['ts']if a else 0,b['ts']),[describe(old),describe(new)],tuple(k or '' for k in pair)


def points(t):
    regions=set(locations(t))&set(REGIONS)
    if not regions:return
    region,=regions
    z=data(t)
    obj=archive()
    source=records(t,EDITION)
    for new,label in ((False,CUT),(True,POINT)):
        values=[];dates=[];ids=[]
        for i,(cut,start)in enumerate(zip(z['times'],z['start'],strict=True)):
            if z['source'][i]=='support':
                stamp,pair,tag=(0,0),[describe({})]*2,('','')
            else:
                stamp,pair,tag=from_issue(obj,region,int(cut),int(start if new else cut))
                # A change of target window must never change what edition can be opened.
                np.testing.assert_array_equal(stamp,source['times'][i])
                np.testing.assert_array_equal(tag,source['traces'][i])
            dates.append(stamp);ids.append(tag)
            values.append([list(row.values())for row in pair])
        yield label,dict(terms=list(describe({})),values=np.array(values),times=np.array(dates),traces=np.array(ids))


def delayed(clock,values,arrival):
    # The control is the last previous decision's observable release. No next-day match or fill.
    ix=np.searchsorted(clock,clock,side='left')-1
    earlier=np.maximum(ix,0)
    past=np.where((ix>=0)[:,None],values[earlier],np.nan)
    dates=np.column_stack([np.where(ix>=0,arrival[earlier],0),arrival])
    return dict(values=np.stack([past,values],1),times=dates,traces=dates.astype(str))


def exchanges(t):
    z=data(t)
    clock=z['times']
    values={};when={}
    for key in (*MARKETS,*VOLATILITY):
        f=instrument(key)
        code=MARKETS.get(key,VOLATILITY.get(key))
        ix=np.searchsorted(f['clock'],clock)
        inside=z['source']!='support'
        k=ix.clip(max=len(f['clock'])-1)
        assert np.array_equal(f['clock'][k[inside]],clock[inside])
        valid=ix<len(f['clock'])
        valid&=clock==f['clock'][k]
        values[key]=np.where(valid[:,None],f['x'][k],np.nan)
        when[key]=np.where(valid,f['when'][k],0)
        name=code+(' quotes'if key in MARKETS else ' implied volatility')
        yield name,dict(terms=f['fields'],**delayed(clock,values[key],when[key]))
    a,b='VIX9D','VIX3M'
    ok=(when[a]==when[b])&(when[a]>0)
    diff=np.where(ok[:,None],values[a]-values[b],np.nan)
    yield TERM,dict(terms=['log ratio','one session difference','five session difference'],
               **delayed(clock,diff,np.where(ok,when[a],0)))


@lru_cache(2)
def mosaic(paired):
    gaps=CLOCKS if paired else CLOCKS[:1]
    p=receipt(gaps)
    note=read(p)
    assert note['spec']['observations']==list(gaps) and note['file']==sha(p.with_suffix('.npz'))
    with np.load(p.with_suffix('.npz'),allow_pickle=False)as f:
        return dict(f)


def observations(t,paired):
    regions=set(locations(t))&set(REGIONS)
    if not regions:return
    region,=regions
    z=data(t)
    clock=z['times']
    f=mosaic(paired)
    j=f['sites'].tolist().index(REGIONS[region])
    ix=np.searchsorted(f['times'],clock).clip(max=len(f['times'])-1)
    ok=f['times'][ix]==clock
    curr=np.where(ok[:,None],f['values'][ix,j,0],np.nan)
    latest=np.where(ok,clock-CLOCKS[0]*60+1200,0)
    if paired:
        past=np.where(ok[:,None],f['values'][ix,j,1],np.nan)
        dates=np.column_stack([np.where(ok,clock-CLOCKS[1]*60+1200,0),latest])
        yield MAP+' two hours',dict(terms=f['terms'],values=np.stack([past,curr],1),times=dates,traces=dates.astype(str))
        adv=np.where(ok[:,None],f['motion'][ix,j],np.nan)
        yield DRIFT,dict(terms=np.r_[f['terms'],f['detail']],**delayed(clock,np.column_stack([curr,adv]),latest))
    else:
        yield MAP,dict(terms=f['terms'],**delayed(clock,curr,latest))


def index(typ):return ROOT/typ/'complete.json'


def config(typ):
    files=[sha(receipt(CLOCKS if typ=='transport'else CLOCKS[:1]))]
    if typ=='releases':files+=[sha(MARK),sha(note()),*[sha(mark(k))for k in (*MARKETS,*VOLATILITY)]]
    return dict(code=sha(Path(__file__)),sources=files,contract=sha(SETUP),group=typ,
          readers=[sha(Path(m.__file__))for m in (value_vintages,value_raster,value_marketwire)])


def generate(typ):
    start=monotonic()
    dest=index(typ)
    cfg=config(typ)
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    tasks={}
    for t in TASKS:
        z=data(t)
        items=[*observations(t,typ=='transport')]
        if typ=='releases':items+=[*points(t),*exchanges(t)]
        task={}
        for name,fields in items:
            assert name not in task
            terms,x,stamp=fields['terms'],fields['values'],fields['times']
            assert len(terms)==len(set(terms)) and x.shape==(len(z['ids']),2,len(terms))
            assert (stamp<=z['times'][:,None]).all() and (stamp>=0).all()
            seen=np.isfinite(x).any(-1)
            assert not np.any(seen & (stamp==0))
            assert not np.any(seen.all(1) & (stamp[:,0]>stamp[:,1]))
            path=dest.parent/t/(digest(name)[:16]+'.npz')
            key=save_npz(path,**fields,ids=z['ids'])
            task[name]=dict(hash=key,file=path.name,observed=int(seen[:,1].sum()))
        tasks[t]=task
        print(utc(),t,len(task),round(monotonic()-start,1))
    publish(dest,dict(tasks=tasks,spec=cfg,utc=utc(),seconds=monotonic()-start))


@lru_cache(240)
def catalog(t,typ):
    meta=read(index(typ))
    assert meta['spec']==config(typ)
    return meta['tasks'][t]


@lru_cache(260)
def get(t,typ,name):
    entry=catalog(t,typ).get(name)
    if entry is None:return None
    path=index(typ).parent/t/entry['file']
    assert sha(path)==entry['hash']
    with np.load(path,allow_pickle=False)as f:d=dict(f)
    np.testing.assert_array_equal(data(t)['ids'],d['ids'])
    return d


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('kind',choices=TYPES)
    generate(p.parse_args().kind)

