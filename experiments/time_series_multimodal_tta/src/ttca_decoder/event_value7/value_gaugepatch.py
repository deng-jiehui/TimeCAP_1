"""Forecast only the newly recovered, reduced-layout reports. Previously frozen forecasts never change."""
from value_gaugeedition import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    Counter,ArgumentParser,codes,CALENDAR,CYCLES,SIGN,REGISTER,SHELF,marker,edition,verify,gzip,re,
    observation,DONE,WAIT,ROOT,catalog,stop,AREA,END)
from value_gaugetape import VAULT
from value_stationletters import (digest,write_file,timekey,datetime,timezone,BUFFER,H,decode,COLUMNS,
       save,as_bytes,lru_cache,defaultdict,OBSERVED,REPORTS,HOURS,OFFSET)
from value_bulletin import (ROWS,OPTIONAL,snapshot,POINTS)
import value_stationletters,value_weathercodes,value_gaugestations,value_bulletin
import csv,json
from value_gaugeedition import ADD,RECEIPT,LOCAL,SECTION,extra
from value_caseweather import (assemble,actual,DELAY,DAY,VALID,DEN,HEAD,WORDS,TEXT,days)
from value_witnessmodel import TRAINED,MISPAIRED,AVERAGE,AXES,produce,UNIT,K,RIDGE
from value_witnessskill import auxiliary
from value_gaugetape import monitor,marker as panel_marker
from unittest.mock import patch
import value_caseweather,value_witnessmodel,value_gaugeedition,value_witnessskill

REPAIRED=ADD/'paired'
BOX=LOCAL/'paired'
SERVICE='C1'


def subset(z):
    active=np.flatnonzero((z['when']>0).any(0))
    assert len(active)
    out={k:z[k][:,active]for k in ('x','ids','y','when','due','bill')}
    out.update(time=z['time'],entities=np.asarray(z['entities'])[active],
               consequences=z['consequences'],rows=active)
    assert not (np.asarray(z['when'])>0).any(0)[np.setdiff1d(np.arange(z['when'].shape[1]),active)].any()
    return out


def expand(h):
    with patch.object(value_caseweather,'reports',extra):
        z=assemble(h)
    u=subset(z)
    old=catalog(SERVICE,h)
    np.testing.assert_equal(old['time'],u['time'])
    np.testing.assert_equal(old['entities'][u['rows']],u['entities'])
    assert not np.any(old['when'][:,u['rows']]>0)
    assert set(u['entities'])==set(read(RECEIPT)['kept'])
    assert u['due'].max()<stop(SERVICE)
    assert not np.any(np.isfinite(u['x'][:,:,[5,6,9,11,19]]))
    return u


def f(h):return REPAIRED/(str(h)+'.json')
def target(h):return BOX/(str(h)+'.npz')


def settings(h):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),lag=h,source=sha(RECEIPT),
         cutoff=stop(SERVICE),outcomes=sha(OBSERVED),observations=sha(REPORTS),delay=BUFFER,
         minimum=K,ridge=RIDGE,step=UNIT,original=sha(panel_marker(SERVICE)),width=[VALID,DEN],
         modules=[sha(Path(v.__file__))for v in (value_caseweather,value_witnessmodel,
             value_gaugeedition,value_witnessskill)])


def prepare(h):
    tic=monotonic();spec=settings(h)
    if not f(h).exists():
        z=expand(h);p,logs=produce(z)
        values={k:z[k]for k in ('when','time','rows','entities','ids','x','bill')}
        values.update(p)
        assert 'y'not in values and 'due'not in values
        stats=auxiliary(z,p,SERVICE,h)
        write_file(target(h),values)
        issue=int((z['when']>0).sum());ok=int((z['due']>0).sum())
        publish(f(h),dict(spec=spec,rows=z['entities'].tolist(),file=sha(target(h)),available=issue,
              known=ok,training=table(REPAIRED/(str(h)+'_training.csv'),logs),summaries=stats,
              valid=int(np.isfinite(p[TRAINED]).sum()),utc=utc(),seconds=monotonic()-tic))
    a=read(f(h));assert a['spec']==spec and a['file']==sha(target(h))
    print(utc(),h,a['available'],a['known'],a['valid'],round(a['seconds'],2),flush=True)


@lru_cache(2)
def scores(h=0):
    a=read(f(h));assert a['spec']==settings(h)and a['file']==sha(target(h))
    with np.load(target(h),allow_pickle=False)as src:
        return {k:src[k]for k in (*AXES,'through','time','rows','when','ids','bill','entities','x')}


@lru_cache(1)
def repaired():
    base=monitor(SERVICE)
    new=scores()
    j=new['rows'];seen=new['when']>0
    assert not base['active'][:,j].any()
    out={k:v.copy()for k,v in base.items()}
    for k in AXES:out[k][:,j]=new[k]
    out['active'][:,j]=seen
    out['when'][:,j]=new['when']
    out['charge'][:,j]=new['bill']
    out['through']=np.maximum(out['through'],new['through'])
    assert (out['through']<new['time']).all()
    assert (out['when']<new['time'][:,None]).all()
    for k in AXES:np.testing.assert_equal(base[k][base['active']],out[k][base['active']])
    assert not np.any(np.isfinite(out[TRAINED])&~out['active'][:,:,None])
    return out


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--delay',type=int,choices=DELAY,nargs='+',default=list(DELAY))
    q=p.parse_args()
    for h in q.delay:prepare(h)
    if 0 in q.delay:
        v=repaired()
        print(utc(),int(v['active'].sum()),int(v['active'].any(0).sum()))
