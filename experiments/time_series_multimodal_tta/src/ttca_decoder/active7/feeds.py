"""Time and unit adapters. They publish the whole eligible menu and never rank sources."""
from types import SimpleNamespace as NS
import warnings
import numpy as np
from scipy.special import softmax
from protocol import paths, prefix, read


def summarize(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.hstack([f(x,axis=1) for f in (np.nanmean,np.nanmax,np.nanmin)])


def weather(z,notes):
    assert notes['clock']['no_future'] and notes['zone']['min_lead_minutes']>=15
    assert all(v['min_lead']>=v['assumed_release_lag'] for v in notes.values()
               if 'assumed_release_lag' in v)
    assert all(v['minutes_before_cutoff'][0]>=20 for v in notes.values() if 'minutes_before_cutoff' in v)
    assert all(v['min_lead_minutes']>=15 for v in notes.values() if 'min_lead_minutes' in v)
    age=z['clock_lag'].astype(int)
    idx=np.arange(len(age))-age
    assert set(age)<= {0,1}
    # Copy the archived causal filter. The innovation is computed from the preceding day's thermometer.
    delta=np.median(z['clock_error'][:,:,0]-z['clock_error'][:,:,1],axis=1)
    odds=-np.log(20.)
    for i in range(len(age)):
        if i: odds=odds*(.5**(1./7))+np.clip(delta[i],-3.,3.)
        assert age[i]==int(odds<=0)
    def field(name):
        a=z['field_'+name][idx.clip(0)].astype(float)
        a[idx<0]=np.nan
        return a
    def avg(x):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            return np.nanmean(x,axis=1)
    def grid(key):
        return summarize(avg(field(key)))
    area=field('zones')
    present=(area[:,:,5]>0)&(area[:,:,3]<24)&(area[:,:,4]>0)
    clause=np.where(present[:,:,None],area[:,:,:3],np.nan)
    clause[:,:,0]=np.where(clause[:,:,0]>=0,clause[:,:,0],np.nan)
    return {'GFS 18Z station outlook':grid('global'), 'NAM 12Z regional outlook':grid('local'),
            'Surface station observations':grid('surface'), 'Aviation forecast bulletin':grid('aviation'),
            'District forecast clauses':summarize(clause), 'Previous GFS 12Z outlook':grid('previous')},age


def markets(z,notes):
    for name in ('SPXUSD','JPXJPY','USDJPY'):
        assert notes[name]['lead_minutes_min']>=5
    for name in ('VIX','VVIX','VXN','RVX','SKEW'):
        assert notes[name]['age_days'][0]>=1
    # Never use the legacy target-dependent ETF subset. Both markets get the identical feeds.
    cross=z['cross']
    return {'Tokyo index intraday quotes':z['fresh'], 'US index intraday quotes':cross[:,:7],
            'USD JPY intraday quotes':cross[:,7:], 'Option volatility indices':z['reported'],
            'ETF volume and trading ranges':z['detail'], 'US breadth and sector moves':z['context']},np.zeros(len(cross),int)


def clinics(z,notes):
    assert notes['ili']['age_days'][0]>0
    r=z['reported']
    return {'Released outpatient incidence':z['independent'], 'Clinic participation':r[:,[0,1,7,8]],
            'Patient age distribution':r[:,[2,3,4,5,6,9,10,11,12,13]]},z['context'][:,-1].astype(int)


def contract(task,x,y):
    """Convert native thresholds into a dimensionless increment. Only m supervised rows."""
    group=task.split('_')[0]
    n=len(x); m=len(y)
    if group=='weather':
        # Rain is binary and historical rainfall is absent from the five measured channels.
        loc=np.zeros(n); unit=np.ones(n); target=y.astype(float); edges=[.5]
        seq=x.copy()
    elif group=='finance':
        j=2 if task.endswith('nikkei') else 0
        seq=100*(x[:,1:]/x[:,:-1]-1)
        loc=np.zeros(n); unit=np.sqrt((seq[:,:,j]**2).mean(1)); edges=[-1.,1.]
        target=seq[1:m+1,-1,j]
    else:
        edges=[7.84 if task.endswith('mortality') else 6.26]
        loc=x[:,-1,3]; seq=x.copy()
        unit=np.sqrt((np.diff(x[:,:,3],axis=1)**2).mean(1))
        target=loc[1:m+1]
    assert (unit>0).all()
    np.testing.assert_array_equal(np.digitize(target,edges),y)
    cuts=(np.asarray(edges)[None,:]-loc[:,None])/unit[:,None]
    a=np.diff(seq,axis=1)
    h=np.hstack((seq[:,-1],seq.mean(1),seq.std(1),seq[:,-4:].mean(1),a[:,-1],a[:,-4:].mean(1),
                 a.std(1),np.log(unit[:,None])))
    return (target-loc[:m])/unit[:m],cuts,h


def load(task,rec):
    m,c,n=[rec[k] for k in ('m','c','n')]
    p=paths(task)
    x,ids,dates,texts=[prefix(p['encoder'],k,n) for k in ('x','ids','dates','texts')]
    y=prefix(p['encoder'],'train_y',m).astype(int)
    target,cuts,h=contract(task,x.astype(float),y)
    group=task.split('_')[0]
    notes=read(p['external'].with_suffix('.json'))['notes']
    with np.load(p['external']) as z:
        menu,age={'weather':weather,'finance':markets,'healthcare':clinics}[group](z,notes)
        history=z['history'].astype(float)
        missing=np.zeros(n,bool)
        if group=='weather':
            idx=np.arange(n)-age
            missing=~(np.isfinite(z['field_global'][idx.clip(0),:,:,2]).any((1,2))|
                      np.isfinite(z['field_local'][idx.clip(0),:,:,2]).any((1,2)))|(idx<0)
        elif task.endswith('nikkei'):
            from bias_calendar import tokyo_sessions
            missing[1:]=tokyo_sessions(dates[:-1],dates[1:])==0
    with np.load(p['base']) as f:
        k=f['logits'].shape[-1]
        r=softmax(.5*(f['logits']+np.eye(k)[f['vote']]),axis=2)
        np.testing.assert_array_equal(r.argmax(-1),f['label_timecap'])
    with np.load(p['q']) as f:
        assert (int(f['m']),int(f['c']),int(f['n']))==(m,c,n)
        q=np.where(missing[None,:,None],f['prior_paired'][:,0],f['p_coarse'])
    assert len(target)==m and len(cuts)==len(age)==n and k==cuts.shape[1]+1
    assert history.shape==(n,1024) and all(len(v)==n for v in menu.values())
    return NS(task=task,m=m,c=c,n=n,k=k,ids=ids,dates=dates,texts=texts,age=age,y=y,target=target,
              cuts=cuts,h=h,words=history,names=list(menu),tools=list(menu.values()),r=r,q=q)
