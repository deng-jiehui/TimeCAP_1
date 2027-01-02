"""A current observation is not an issued forecast. Separate its identifier, cost, and settled history."""
from value_gaugepatch import (OUT,SEED,SEEDS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,observation,DONE,WAIT,ROOT,catalog,stop,VAULT,digest,write_file,
    lru_cache,OBSERVED,REPORTS,OFFSET,H,DAY,DELAY,VALID,DEN,TEXT,actual,
    TRAINED,MISPAIRED,AVERAGE,AXES,produce,UNIT,K,RIDGE,auxiliary,SERVICE,repaired,f as patch_note)
from value_weathercodes import FIELDS
from value_caseweather import pack
from value_witnessmodel import EVENT_MIN,EPS
from value_gaugetape import monitor,marker
import value_caseweather,value_witnessmodel,value_weathercodes,value_stationletters,value_witnessskill

LOG=ROOT/'indicated'
POOL=VAULT/'indicated'
OBSERVATION='single_report'
DESCRIPTION='Original hourly weather observation. Proxy predicted from prior reports, not an issued forecast.'
DURATION=23


def transcript(z,delay):
    assert delay in DELAY
    days=z['time'];sites=z['entities'];shape=(len(days),len(sites))
    when=np.zeros(shape,np.int64);row=np.full(shape,-1,np.int32);stamp=np.zeros_like(when)
    values=np.full((*shape,len(FIELDS)),np.nan)
    ids=np.full(shape,'',dtype='U64')
    for j,key in enumerate(sites):
        doc=observation(key[1:]);u=doc['clock']
        i=np.searchsorted(days,u)
        np.testing.assert_equal(days[i],u)
        assert np.all(np.diff(u)>0)
        a=delay//H
        ok=doc['row'][:,a]>=0
        k=i[ok];ts=doc['stamp'][ok,a];line=doc['row'][ok,a]
        assert len(np.unique(line))==len(k)
        available=ts+WAIT+delay
        assert ((days[k]-H<=available)&(available<days[k])).all()
        when[k,j]=available;row[k,j]=line;stamp[k,j]=ts
        ids[k,j]=[key+'@'+str(q)+'#'+str(r)for q,r in zip(ts,line,strict=True)]
        values[k,j]=doc['x'][ok,a]
    assert np.array_equal(when>0,np.isfinite(values).any(-1))
    return dict(when=when,row=row,stamp=stamp,ids=ids,x=values)


def settlement(z,x,delay):
    # Only the independently archived station outcomes strictly before the development boundary.
    assert read(OBSERVED)['file']==sha(REPORTS)
    before=stop(SERVICE)
    latest=z['time']+DAY+OFFSET+WAIT+delay
    i=np.flatnonzero(latest<before)
    shape=x['when'].shape
    y=np.full((*shape,len(TEXT)),-1,np.int8);due=np.zeros(shape,np.int64)
    with np.load(REPORTS,allow_pickle=False)as receipt:
        np.testing.assert_equal(['K'+r for r in receipt['codes']],z['entities'])
        hours=z['time'][i,None]+np.arange(1,DURATION+1)*H
        col=receipt['hours'].searchsorted(hours)
        np.testing.assert_equal(receipt['hours'][col],hours)
        valid,u=actual(receipt['y'][:,col,:].transpose(1,0,2,3))
    observed=(x['when'][i]>0)&valid
    y[i]=np.where(observed[:,:,None],u,-1)
    due[i]=np.where(observed,latest[i,None],0)
    overlap=(z['due']>0)&(due>0)
    assert overlap.any()and np.all(due[overlap]==z['due'][overlap]+delay)
    np.testing.assert_equal(y[overlap],z['y'][overlap])
    return y,due


def prepare(delay):
    catalog_=catalog(SERVICE);assert catalog_['duration']==DURATION
    np.testing.assert_equal(catalog_['consequences'],TEXT)
    x=transcript(catalog_,delay)
    y,due=settlement(catalog_,x,delay)
    return pack(x['ids'],catalog_['entities'],catalog_['descriptions'],FIELDS,TEXT,DESCRIPTION,
        x['x'],catalog_['time'],x['when'],(x['when']>0).astype(int),y,due,
        dict(row=x['row'],stamp=x['stamp']))


def config(delay):
    assert delay in DELAY
    return dict(code=sha(Path(__file__)),input=sha(DONE),observed=sha(OBSERVED),settlement=sha(REPORTS),
        order=sha(marker(SERVICE)),coverage=sha(patch_note(0)),seed=SEED,seeds=list(SEEDS),
        delay=delay,buffer=WAIT,offset=OFFSET,cut=stop(SERVICE),duration=DURATION,minimum=K,minimum_site=EVENT_MIN,
        ridge=RIDGE,block=UNIT,epsilon=EPS,fraction=[VALID,DEN],features=list(FIELDS),
        modules=[sha(Path(v.__file__))for v in (value_caseweather,value_weathercodes,
                    value_stationletters,value_witnessmodel,value_witnessskill)])


def folder(delay):return LOG/OBSERVATION/str(delay)
def book(delay):return folder(delay)/'complete.json'
def path(delay):return POOL/OBSERVATION/(str(delay)+'.npz')


def summary(z,p,missing,delay):
    quantities=[]
    for j,key in enumerate(z['entities']):
        valid=(z['when'][:,j]>0)
        rows=(z['due'][:,j]>0)
        usable=np.isfinite(p[TRAINED][:,j]).any(-1)
        quantities.append(dict(station=key,forecast_absent=int(missing[j]),
              records=int(valid.sum()),settled=int(rows.sum()),estimates=int(usable.sum()),
              available_prior=int((usable&(z['time']<stop(SERVICE))).sum())))
    # Duplicated station issuances do not increase the weight of a given date.
    all_=auxiliary(z,p,SERVICE,delay)
    cleared=z|dict(due=np.where(missing[None],z['due'],0))
    gap=auxiliary(cleared,p,SERVICE,delay)
    return quantities,all_,gap


def run(delay):
    tic=monotonic();spec=config(delay)
    f=book(delay)
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        z=prepare(delay);r,b=produce(z)
        # Offline coverage audit only. Planning must never use future service availability.
        missing=~repaired()['active'].any(0)
        rows,all_,gap=summary(z,r,missing,delay)
        live={k:v for k,v in z.items()if k in ('stamp','row','time','when','ids','bill','entities','x')}
        live.update(r)
        assert not {'y','due'}&live.keys()
        write_file(path(delay),live)
        links={name:table(f.parent/(name+'.csv'),data)for name,data in
            [('issuers',rows),('all',all_),('uncovered',gap),('fits',b)]}
        publish(f,dict(config=spec,reports=int((z['when']>0).sum()),mature=int((z['due']>0).sum()),
             links=links,hash=sha(path(delay)),utc=utc(),seconds=monotonic()-tic))
    d=read(f);assert d['config']==spec and d['hash']==sha(path(delay))
    for k,v in d['links'].items():assert sha(f.parent/(k+'.csv'))==v
    print(utc(),delay,d['reports'],d['mature'],round(d['seconds'],1),flush=True)
    return d


@lru_cache(2)
def measurements(delay=0):
    assert book(delay).exists();run(delay)
    with np.load(path(delay),allow_pickle=False)as z:
        return {k:z[k]for k in (*AXES,'through','stamp','row','when','ids','bill','entities','time')}


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--lag',type=int,nargs='+',choices=DELAY,default=list(DELAY))
    for h in p.parse_args().lag:run(h)
