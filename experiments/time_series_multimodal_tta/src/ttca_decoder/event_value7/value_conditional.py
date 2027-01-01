"""Frozen per-issuer nonlinear evidence contexts. One query never attends to another query."""
from value_incontext import (HOME,STAGES,SEEDS,SEED,OUT,Path,np,read,publish,table,sha,digest,utc,
         monotonic,ArgumentParser,lru_cache,store,context,predict_one,start,spec,flock,LOCK_NB,LOCK_EX)
from value_contexts import (inputs,stamp as scenarios,available,VIEWS)
from value_unite import unique,TASKS
import value_contexts,value_incontext
import hashlib

ROOT=HOME/'issued'
CACHE=HOME/'predictions'
DEFAULT=('blind','full')


def signature(a):
    return (a.shape,str(a.dtype),hashlib.sha256(a.tobytes(order='C')).hexdigest())


def predict(x,y,u,seed,device):
    # Reuse only an identical model, support, training context, preprocessor, query order and seed.
    identity=digest([sha(Path(value_incontext.__file__)),value_incontext.CHECKSUM,
          value_incontext.SIZE,value_incontext.COUNT,seed,*[signature(v)for v in (x,y,u)]])
    output=CACHE/identity[:2]/(identity+'.npz')
    ready=output.with_suffix('.json')
    if ready.is_file():
        note=read(ready)
        assert note['identity']==identity and note['data']==sha(output)
        with np.load(output,allow_pickle=False)as d:return d['p'],False,identity
    tic=monotonic()
    model=context(x,y,seed)
    p=predict_one(model,u)
    assert p.shape==(len(u),len(set(y))) and (p>=0).all()and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(1),1.,atol=1.e-7)
    publish(ready,dict(identity=identity,data=store(output,dict(p=p)),seed=seed,device=device,utc=utc(),
            rows=len(u),inputs=len(x),width=x.shape[1],seconds=monotonic()-tic))
    return p,True,identity


def stamp(s,k):return ROOT/s/k/'complete.json'


def configuration(s,k):
    return dict(conditions=sha(scenarios(s)),preflight=spec(s),generator=sha(Path(value_contexts.__file__)),
           program=sha(Path(__file__)),view=k,seeds=list(SEEDS))


def forecast(s,k,dev):
    tic=monotonic()
    note=stamp(s,k);cfg=configuration(s,k)
    if note.is_file():
        for t in TASKS:retrieved(t,s,k)
        return
    assert not (OUT/'frozen.json').exists()
    saved={};rows=[];tasks={}
    nnew=nold=0;last=''
    for idx,(t,g,r) in enumerate(available(s),1):
        if t not in tasks:
            d=unique(t,s)
            n=len(d['ix']);m=value_incontext.data(t)['p'].shape[-1]
            tasks[t]=dict(eligible=np.zeros(n,bool),coded=np.zeros(n,bool),ix=d['ix'],
                       p=np.zeros((len(SEEDS),n,m)))
        x,y,u=inputs(t,r,k)
        matrix=tasks[t];positions=r['pos']
        assert not matrix['eligible'][positions].any()
        np.testing.assert_array_equal(matrix['ix'][positions],r['query'])
        for j,seed in enumerate(SEEDS):
            p,paid,cache=predict(x,y,u,seed,dev)
            matrix['p'][j,positions]=p
            nnew+=int(paid);nold+=int(not paid)
            rows.append(dict(task=t,issuer=g,seed=seed,history=len(x),now=len(u),
                     width=u.shape[1],cache=cache,executed=int(paid)))
        matrix['eligible'][positions]=True
        matrix['coded'][positions]=r['coded']
        if idx%8==0 or t!=last:
            print(utc(),s,k,t,idx,'panels',nnew,'new',nold,'reuse',round(monotonic()-tic,1))
        last=t
    for t in TASKS:
        x=tasks[t]
        np.testing.assert_allclose(x['p'].sum(-1),np.broadcast_to(x['eligible'],x['p'].shape[:-1]))
        saved[t]=store(note.parent/(t+'.npz'),x)
    publish(note,dict(spec=cfg,tasks=saved,details=table(note.parent/'inputs.csv',rows),new=nnew,
                       reused=nold,seconds=monotonic()-tic,utc=utc()))
    print(utc(),s,k,'sealed',len(rows)//len(SEEDS),round(monotonic()-tic,1))


@lru_cache(28)
def retrieved(t,s,k):
    f=stamp(s,k);d=read(f)
    q=f.parent/(t+'.npz')
    assert d['spec']==configuration(s,k)and sha(q)==d['tasks'][t]
    with np.load(q,allow_pickle=False)as z:a=dict(z)
    np.testing.assert_array_equal(unique(t,s)['ix'],a['ix'])
    return a


def run(stages,views,physical):
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'reading.lock').open('a+') as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        jobs=[(s,v)for s in stages for v in views]
        if all(stamp(s,k).exists()for s,k in jobs):
            for s,k in jobs:
                for t in TASKS:retrieved(t,s,k)
            return
        # Hardware check precedes all parameter loading. Physical RTX 3090 0 or 1 maps to logical 2 or 3.
        device=start(physical)
        for s,v in jobs:forecast(s,v,device)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=STAGES)
    p.add_argument('--views',nargs='+',choices=VIEWS,default=list(DEFAULT))
    p.add_argument('--physical',choices=(0,1),type=int,required=True)
    a=p.parse_args()
    run(a.stages,a.views,a.physical)
