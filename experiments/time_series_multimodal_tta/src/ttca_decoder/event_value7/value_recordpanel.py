"""A receipt names a source. Its utility can be checked against a different external witness."""
from value_directreport import (OUT,SEED,SEEDS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,observation,DONE,WAIT,ROOT,catalog,stop,VAULT,digest,write_file,
    lru_cache,OBSERVED,REPORTS,OFFSET,H,DAY,DELAY,VALID,DEN,TEXT as CONDITIONS,actual,DURATION,
    TRAINED,MISPAIRED,AVERAGE,AXES,produce,UNIT,K,RIDGE,auxiliary,SERVICE,repaired,patch_note,
    book as obs_file,path as obs_path,run as verify_obs)
from value_gaugepatch import scores
from value_gaugetape import monitor,marker,feed,numeric,EXCHANGE,PANEL,TASKS,scope,calendar
import value_gaugetape,value_gaugepatch,value_witnesssync,value_directreport,value_caseweather

WORK=ROOT/'cross_report'
BANK=VAULT/'cross_report'
BULLETIN='issue'
LIVE='obs'
SERIES='record'
OBS_PREFIX='OBS_'
STAGE=WORK/'inputs'


def refresh(z):
    # Check actual reports strictly seen prior to calibration. No prediction-day observation is a label.
    assert read(OBSERVED)['file']==sha(REPORTS)
    ceiling=stop(SERVICE);limit=z['time']+DAY+WAIT+OFFSET
    i=np.flatnonzero(limit<ceiling)
    y=np.full_like(z['y'],-1);due=np.zeros_like(z['due'])
    with np.load(REPORTS,allow_pickle=False)as raw:
        np.testing.assert_equal(z['entities'],['K'+r for r in raw['codes']])
        hours=z['time'][i,None]+np.arange(1,DURATION+1)*H
        pos=raw['hours'].searchsorted(hours)
        np.testing.assert_equal(raw['hours'][pos],hours)
        valid,u=actual(raw['y'][:,pos,:].transpose(1,0,2,3))
    y[i]=np.where(valid[:,:,None],u,-1)
    due[i]=np.where(valid,limit[i,None],0)
    old=z['due']>0
    np.testing.assert_equal(due[old],z['due'][old])
    np.testing.assert_equal(y[old],z['y'][old])
    # A witness can settle a later observation even with no advisory of its own today.
    ids=np.array([str(k)+'@'for k in z['entities']])
    code=np.char.add(ids[None,:],z['time'][:,None].astype(str))
    return dict(y=y,due=due,witness=np.where(due>0,code,''))


def scheduled(z):
    extra=scores()
    u=extra['rows'];p=repaired()
    result={k:z[k].copy()for k in ('ids','when','x','bill')}
    for k,v in result.items():v[:,u]=extra[k]
    np.testing.assert_equal(p['charge'],result['bill'])
    np.testing.assert_equal(p['when'],result['when'])
    return result|dict(keys=z['entities'],label=z['descriptions'])


def current(z):
    assert obs_file(0).exists()
    verify_obs(0)
    with np.load(obs_path(0),allow_pickle=False)as a:
        for k in ('time','entities'):np.testing.assert_equal(a[k],z[k])
        v={k:a[k]for k in ('ids','when','x','bill')}
    names=np.char.add(OBS_PREFIX,z['entities'])
    desc=[f'{name} recent surface observation at {place}'for name,place in zip(names,z['descriptions'])]
    return v|dict(keys=names,label=np.asarray(desc))


def regular(c,z):
    d=monitor(c)
    allowed=d['active']
    x=np.where(allowed[:,:,None],z['x'],np.nan)
    if PANEL[c]==EXCHANGE:
        i,j=np.nonzero(d['updates'])
        if len(i):
            common=np.unpackbits(d['slots'],axis=1,count=int(d['size'])).astype(bool)
            x[i,j]=numeric(feed(),z,i,j,common[i])
            assert np.all(np.isfinite(x[i,j]).any(1))
    return dict(keys=z['entities'],label=z['descriptions'],ids=np.where(allowed,z['ids'],''),
           when=d['when'],bill=d['charge'],x=x)


def inputs(c):
    z=catalog(c)
    if c==SERVICE:
        target=refresh(z)
        sources=[(BULLETIN,scheduled(z)),(LIVE,current(z))]
    else:
        target=dict(y=z['y'],due=z['due'],witness=np.where(z['due']>0,z['ids'],''))
        sources=[(SERIES,regular(c,z))]
    return dict(**target,time=z['time'],entities=z['entities'],events=z['consequences'],
        about=z['about'],meaning=z['descriptions'],streams=[k for k,_ in sources],
        **{k+'_'+f:w for k,v in sources for f,w in v.items()})


def validate(v,before):
    n=len(v['time']);m=len(v['entities'])
    known=v['due']>0
    assert v['due'].shape==(n,m)and v['y'].shape==(n,m,len(v['events']))
    assert np.all(v['due']<before)and np.all((v['due']>v['time'][:,None])==known)
    assert np.array_equal(known,v['witness']!='')and np.all(v['y'][~known]==-1)
    assert np.isin(v['y'][known],(0,1)).all()
    ids=[];cost=[]
    for k in v['streams']:
        when=v[k+'_when'];mask=when>0;x=v[k+'_x'];charge=v[k+'_bill']
        assert x.shape[:2]==(n,m)and np.all(when<v['time'][:,None])
        assert np.array_equal(v[k+'_ids']!='',mask)and np.array_equal(charge>0,mask)
        assert not np.any(np.isfinite(x[~mask]))and not np.isinf(x).any()
        assert np.all(np.isfinite(x[mask]).any(1))
        ids.extend(v[k+'_keys']);cost.append(charge)
    assert len(ids)==len(set(ids))
    count=np.column_stack(cost)
    assert np.all((count==0)|(count==count.max(1)[:,None]))


def cfg(c):
    return dict(program=sha(Path(__file__)),service=c,base=sha(marker(c)),seed=SEED,seeds=list(SEEDS),
       archive=([sha(f)for f in (OBSERVED,REPORTS,obs_file(0),patch_note(0))]if c==SERVICE else []),
       program_hashes=[sha(Path(m.__file__))for m in
            (value_gaugetape,value_gaugepatch,value_directreport,value_caseweather,value_witnesssync)],
       stop=stop(c))


def file(c):return STAGE/(c+'.json')
def asset(c):return BANK/'inputs'/(c+'.npz')


@lru_cache(3)
def panel(c):
    spec=cfg(c);tic=monotonic();p=file(c)
    if not p.exists():
        assert not (OUT/'frozen.json').exists()
        v=inputs(c)
        validate(v,stop(c))
        write_file(asset(c),v)
        rows=[]
        for j,key in enumerate(v['entities']):
            valid=v['due'][:,j]>0
            q=v['y'][valid,j];count=q.sum(0)
            rows.append(dict(witness=key,settled=int(valid.sum()),
               varies=int(((count>0)&(count<len(q))).sum()),
               **{k:int((v[k+'_when'][:,j]>0).sum())for k in v['streams']}))
        publish(p,dict(spec=spec,hash=sha(asset(c)),records=table(p.with_suffix('.csv'),rows),
            seconds=monotonic()-tic,utc=utc()))
    info=read(p)
    assert info['spec']==spec and info['hash']==sha(asset(c))and info['records']==sha(p.with_suffix('.csv'))
    with np.load(asset(c),allow_pickle=False)as z:return dict(z)


if __name__=='__main__':
    ArgumentParser().parse_args()
    for c in PANEL:
        v=panel(c)
        print(utc(),c,len(v['entities']),v['streams'],int((v['due']>0).sum()),flush=True)
