"""Clock-checked original task views. Only training outcomes and chronological calibration."""
from types import SimpleNamespace
import numpy as np
import torch
from origin7_data import gd, limits, source
from origin7_base import anchor
from paper_evidence import align, sources
from bias_calendar import tokyo_sessions


def as_tensor(d,a,kind=torch.float64):
    return torch.as_tensor(a,device=d.device,dtype=kind)


def vector(out,d,channel='history'):
    path=out/'vectors'/f'{d.ds}_{channel}.npz'
    rec=gd.read(path.with_suffix('.json'))
    raw=out/('encoder' if channel=='history' else 'reports')/(d.ds+('.npz' if channel=='history' else '.json'))
    assert rec['model']=='Qwen3-Embedding-0.6B' and rec['seed']==2026
    assert rec['input']==gd.sha(raw) and rec['output']==gd.sha(path)
    with np.load(path) as z:
        for key in ['ids','dates']:
            np.testing.assert_array_equal(getattr(d,key),z[key][:d.n])
        return {k:as_tensor(d,z[k][:d.n]) for k in z.files if k not in ['ids','dates']}


def load(out,ds,device,terminal=False,prefix=None):
    pre=gd.read(out/'preflight.json')
    assert pre['registration']==gd.sha(out/'registration.json')
    skill=pre['tasks'][ds]
    if terminal:
        assert (out/'locked_design.json').exists()
    z,v,cal_y=anchor(out,ds,cal=not terminal)
    with np.load(out/'encoder'/(ds+'.npz')) as f:
        m,c,b=limits(len(f['ids']))
        n=len(f['ids']) if terminal else b
        if prefix is not None:
            assert b<=prefix<=n
            n=prefix
        np.testing.assert_array_equal(f['tr'],np.arange(m))
        np.testing.assert_array_equal(f['cal'],np.arange(c,b))
        d=SimpleNamespace(ds=ds,group=ds.split('_')[0],device=device,m=m,n=n,c=c,b=b,
            k=z.shape[2],tr=f['tr'], ids=f['ids'][:n],x=f['x'][:n].astype(np.float64),
            dates=f['dates'][:n],target=f['train_y'],cal_y=cal_y,eligible=skill['eligible'])
    return complete(out,d,z,v,skill)


def complete(out,d,z,v,skill):
    ds,m,c,b,n=d.ds,d.m,d.c,d.b,d.n
    assert (d.dates[1:]>d.dates[:-1]).all() and len(set(d.ids))==n
    assert m==len(d.target) and b-c==len(d.cal_y)
    d.seed_count=len(gd.SEEDS)
    assert z.shape[0]==d.seed_count
    d.llm=as_tensor(d,v[:,:n-c],torch.long)
    d.logits=as_tensor(d,z[:,:n-c])
    v1=torch.nn.functional.one_hot(d.llm,d.k).double()
    d.weight=skill['selection']['weight']
    d.base=(1-d.weight)*d.logits+d.weight*v1
    d.baseline=d.base.argmax(-1)
    d.text=vector(out,d)['vector']
    d.y=as_tensor(d,d.target,torch.long)
    folder=source(ds)
    e=align(d,folder)
    d.xn=as_tensor(d,d.x)
    d.events=as_tensor(d,e.events)
    d.avail=as_tensor(d,e.ok)
    d.issued,d.cut=e.issued,e.cut
    if d.group=='finance':
        assert (e.issued<=e.cut[:,None]).all() and (e.cut<d.dates).all() and e.ok.all()
        np.testing.assert_array_equal(e.cut[1:].astype('datetime64[D]'),d.dates[:-1].astype('datetime64[D]'))
        market=sources(folder,ds)
        d.codes=tuple(rec['code'] for rec,_ in market)
        d.roles=tuple(rec['role'] for rec,_ in market)
        intraday=[]
        for spec,frame in market:
            approved=frame.set_index('date').loc[e.cut.astype('datetime64[D]').astype(str)]
            assert (approved.issued.to_numpy(str)<=e.cut).all()
            intraday.append(100*np.log(approved.close.to_numpy(float)/approved.open.to_numpy(float)))
        d.intraday=as_tensor(d,np.stack(intraday,axis=1))
        d.delayed='currency' in d.roles
        d.sessions=as_tensor(d,tokyo_sessions(e.cut,d.dates) if d.delayed else np.ones(n))
        j=2 if d.delayed else 0
        ret=100*torch.diff(torch.log(d.xn[:m,-1,j]))
        boundary=100*torch.log1p(ret.new_tensor([-.01,.01]))
        d.threshold=boundary[None].expand(n,-1)
        d.actual=ret
    else:
        assert np.array_equal(e.cut,d.dates)
        assert ((e.issued<d.dates[:,None])|~e.ok).all()
        if d.group=='weather':
            d.forecast=weather(out,d,folder)
            d.actual=None
        else:
            assert np.all(np.diff(d.dates.astype('datetime64[D]')).astype(int)==7)
            d.boundary=7.84 if ds==gd.MORT else 6.26
            d.actual=d.xn[1:m,-1,3]-d.boundary
            d.threshold=d.xn.new_zeros((n,1))
    if d.actual is not None:
        # a continuous realization is available only from the next training window
        assert len(d.actual)==m-1
        label=(d.actual[:,None]>d.threshold[:m-1]).sum(1)
        torch.testing.assert_close(label,d.y[:-1])
    return d


def weather(out,d,folder):
    runs={}
    for role,f in sources(folder,d.ds):
        r=f.set_index('date').reindex(d.dates)
        def bundle(name):
            return r[[name+str(i) for i in range(1,5)]].to_numpy(float)
        if role['tool']=='mos':
            runs[role['cycle']]=np.stack([bundle('p')/100.,bundle('q')],2)
        else:
            assert role['tool']=='taf'
            rain,cov=bundle('rain_q'),bundle('covered_q')
    late,early=runs[18],runs[12]
    latest=np.where(np.isfinite(late),late,early)
    available=np.isfinite(latest[:,:,0])
    m=latest[:d.m,:,0]
    # Missing forecast is unknown, never a report of a zero probability.
    p=np.where(available,latest[:,:,0],np.nanmean(m,0))
    raw=gd.read(out/'reports'/(d.ds+'.json'))['rows'][:d.n]
    fields=('lo','hi','amount','point','wet','snow','age','present')
    t={k:np.zeros((d.n,4)) for k in fields}
    t['point'][:]=-1
    t['amount'][:]=-1
    for i,clauses in enumerate(raw):
        mask=np.zeros(24)
        for j,c in enumerate(clauses):
            for key in fields[:-2]:
                t[key][i,j]=c[key]
            cut=np.datetime64(d.dates[i],'m')
            t['age'][i,j]=int((cut-np.datetime64(c['issued'],'m')).astype(int))/60
            assert c['target']==d.dates[i] and t['age'][i,j]>=.25
            t['present'][i,j]=1
            mask[max(0,c['lo']):min(24,c['hi'])]+=1
        assert mask.max()<=1
    p_old=np.where(np.isfinite(early[:,:,0]),early[:,:,0],p)
    t.update(mos=p, mos_old=p_old,amount_mos=np.nan_to_num(latest[:,:,1]),
             guidance=available,rain=np.nan_to_num(rain),coverage=np.nan_to_num(cov))
    result={k:as_tensor(d,a) for k,a in t.items()}
    result.update(vector(out,d,'issue'))
    return SimpleNamespace(**result)
