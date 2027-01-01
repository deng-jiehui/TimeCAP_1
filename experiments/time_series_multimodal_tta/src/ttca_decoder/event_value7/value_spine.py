"""Native continuous forecasting coordinates for as-of event updates. Never reissue old forecasts."""
from value_data import (HIST,PARTS,TASKS,SEEDS,SEED,OUT,SETUP,sha,digest,Path,np,read,publish,table,
       prefix,patch,nullcontext,paper_inputs,library,align,Task,CONFIG,Density,monotonic,utc,
       ArgumentParser,lru_cache,data,input_path,limits)
from value_last import limit
from value_widen import store
from value_ground import BASE
from dataclasses import asdict
from scipy.linalg import cho_factor,cho_solve
import density,memory,registry

HOME=BASE/'support'
DF=CONFIG.df
PRECISION=CONFIG.precision


@lru_cache(2)
def complete(t):
    # Immutable background inputs previously available at each arrival. Published values only.
    d=data(t)
    n=len(d['ids'])
    hist=HIST/'vectors'/(t+'_history.npz')
    note=read(hist.with_suffix('.json'))
    assert note['output']==sha(hist) and note['model']=='Qwen3-Embedding-0.6B'
    np.testing.assert_array_equal(prefix(hist,'ids',n).ravel(),d['ids'])
    x=prefix(input_path(t),'x',n)
    with np.load(input_path(t),allow_pickle=False)as src:shape=src['x'].shape[1:]
    x=x.reshape(n,*shape)
    embeddings=prefix(hist,'vector',n).astype(float)
    fields=list(d['fields'])
    streams,clocks,dates=library(False)
    assert np.array_equal(clocks[t][:n],d['times'])
    values=[]
    for j,name in enumerate(fields):
        u,at=align(next(r for r in streams if r.name==name),clocks[t][:n],dates[t][:n])
        np.testing.assert_array_equal(at,d['observed'][:,j])
        assert np.all(at<=d['times'])
        values.append(u)
    return x,embeddings,tuple(values)


def boundary(t,stage):
    z=data(t)
    first=limit(t,stage)
    mask=z['end']<first
    assert np.array_equal(mask,np.arange(len(mask))<mask.sum())
    m=int(mask.sum())
    assert 0<m<limits(t)[1] and z['end'][m-1]<first
    return first,m


def base(t,stage):
    first,m=boundary(t,stage)
    z=data(t)
    x,history,tools=complete(t)
    y=prefix(input_path(t),'train_y',m).astype(int).ravel()
    k=z['p'].shape[-1]
    # Use exactly the target representation of the common predictor. Only m settled outcomes are resolved.
    window=dict(ids=z['ids'],dates=z['dates'],x=x,train_y=y,tr=np.arange(m),logits=np.empty((0,k)))
    with patch.object(paper_inputs,'history',return_value=nullcontext(window)):d=paper_inputs.base(t,True)
    assert d.m==m and len(d.target)==m
    np.testing.assert_array_equal((d.target[:,None]>d.cuts[:m]).sum(-1),y)
    from value_data import SPEC
    return Task(SPEC[t]['question'],tuple(SPEC[t]['classes']),d.x,d.h,history,d.cuts,z['summary'],
               d.target,d.y,tuple(z['fields']),tools,z['times'])


def conditioned(d,seed):
    model=Density(d,d.m,seed,CONFIG)
    # Only fit the support. Forecasts are taken from the previously frozen logs.
    fields,beta,noise,scatter=model.fit(tuple(range(len(d.tools))))
    x=np.hstack([f.support for f in fields])
    test=np.hstack([f.open(np.arange(d.m,d.n))for f in fields])
    residual=model.target-x@beta
    deviation=abs(residual)
    size=np.average(deviation,weights=model.w).clip(1.e-6)
    errors=np.column_stack((residual,deviation/size-1.-x@scatter))
    sigma=noise*np.sqrt((DF-2.)/DF)*np.exp(np.tanh(test@scatter))
    # Only the fitted scale is used for transporting a change. The intercept and mean forecast stay frozen.
    assert (sigma>0).all() and np.isfinite(x).all()and np.isfinite(test).all()
    return dict(x=np.vstack((x,test)),errors=errors,w=model.w,sigma=sigma,
                target=model.target,noise=float(noise))


def recipe(stage):
    return dict(stage=stage,seed=SEED,seeds=list(SEEDS),data=sha(SETUP),rules=asdict(CONFIG),
            modules=[sha(Path(mod.__file__))for mod in (density,memory,registry,paper_inputs)],
            program=sha(Path(__file__)))


def stamp(stage):return HOME/stage/'complete.json'


def run(stages):
    tic=monotonic()
    opened={}
    for stage in stages:
        f=stamp(stage)
        if f.exists():
            for t in TASKS:load(t,stage)
            continue
        opened[stage]=dict(spec=recipe(stage),files={})
    if not opened:return
    assert not (OUT/'frozen.json').exists()
    for t in TASKS:
        for stage,marker in opened.items():
            start=monotonic()
            q=stamp(stage).parent/(t+'.npz')
            log=q.with_suffix('.json')
            first,m=boundary(t,stage)
            if not log.exists():
                d=base(t,stage)
                rows=[conditioned(d,s)for s in SEEDS]
                pack={k:np.stack([r[k]for r in rows])for k in rows[0]}
                pack.update(ids=data(t)['ids'],m=m,cuts=d.cuts,actual=d.target)
                publish(log,dict(spec=marker['spec'],cut=first,m=m,last=int(data(t)['end'][m-1]),
                          sha=store(q,pack),seconds=monotonic()-start,utc=utc()))
            info=read(log)
            assert info['spec']==marker['spec']and info['sha']==sha(q) and info['m']==m
            marker['files'][t]=sha(log)
            print(stage,t,'mature support',m,'seconds',round(monotonic()-tic,1))
    for phase,info in opened.items():
        publish(stamp(phase),dict(**info,utc=utc(),seconds=monotonic()-tic))


@lru_cache(6)
def load(t,stage):
    f=stamp(stage)
    state=read(f)
    q=f.parent/(t+'.npz');g=q.with_suffix('.json')
    assert state['spec']==recipe(stage) and state['files'][t]==sha(g)
    note=read(g)
    assert note['sha']==sha(q) and note['last']<note['cut']
    with np.load(q,allow_pickle=False)as r:d=dict(r)
    np.testing.assert_array_equal(d['ids'],data(t)['ids'])
    assert int(d['m'])==boundary(t,stage)[1]==len(d['actual'])
    return d


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',choices=PARTS,nargs='+')
    run(p.parse_args().stages)
