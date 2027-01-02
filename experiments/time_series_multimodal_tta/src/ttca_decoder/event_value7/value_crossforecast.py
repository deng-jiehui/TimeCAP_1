"""Prequential estimates for every external event, verifying entity and incoming report."""
from value_recordpanel import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,BULLETIN,LIVE,SERIES,PANEL,scope,calendar,
    TRAINED,MISPAIRED,AVERAGE,AXES,UNIT,K,RIDGE,stop,panel,file as receipt)
from value_witnessmodel import eligible,aligned
from value_recordpanel import OBS_PREFIX
from scipy.special import expit,logit
import value_recordpanel,value_witnessmodel
from value_casehistory import empirical

STAGE=WORK/'estimates'
VAULT=BANK/'estimates'


def regions():
    sets={}
    for t in TASKS:
        if t in eligible():
            sig=calendar(t),tuple(map(int,scope(t)))
            sets.setdefault(sig,[]).append(t)
    return list(sets.values())


def anchor(t):
    return next(q[0]for q in regions()if t in q)


def inputs(t):
    c=calendar(t);a=panel(c);j=scope(t)
    d={k:a[k][:,j]for k in ('witness','due','y')}
    rows=[(s,int(j_))for s in a['streams']for j_ in j]
    u=dict(time=a['time'],events=a['events'],entities=a['entities'][j],about=a['about'],
           meaning=a['meaning'][j],kind=np.asarray([s for s,_ in rows]),
           on=np.tile(np.arange(len(j)),len(a['streams'])))
    for key in ('ids','bill','when'):
        u[key]=np.concatenate([a[s+'_'+key][:,j]for s in a['streams']],axis=1)
    for key in ('keys','label'):
        u[key]=np.concatenate([a[s+'_'+key][j]for s in a['streams']])
    assert len(set(u['keys']))==len(rows)
    # Inputs remain separate. Only the report actually selected may be shown.
    return u|d,[a[s+'_x'][:,r]for s,r in rows]


def once(v):
    # Charge exactly one example per distinct public release. An unchanged release is not a new exposure.
    ok=np.zeros_like(v,bool)
    for j in range(v.shape[1]):
        ix=np.flatnonzero(v[:,j]!='')
        _,pos=np.unique(v[ix,j],return_index=True)
        ok[ix[pos],j]=True
    return ok


def prepare(z):
    # A new forecast can be made only from a distinct public record; subsequent repeats are identifiable.
    first=once(z['ids'])
    unique=once(z['witness'])
    assert np.all(~first|(z['when']>0))and np.all(~unique|(z['due']>0))
    return first,unique


def design(past,current):
    x,u=empirical(past,current)
    def rank(v):
        return np.where(np.isfinite(v),(v-.5)*np.sqrt(12.),0.)
    return rank(x),rank(u)


def coefficients(x,truth,allowed):
    # One Fisher scoring step per event, after centering on earlier, observable exposures only.
    n,m,k=truth.shape;r=x.shape[-1]
    assert allowed.shape==(n,m)and np.isin(truth[allowed],(0,1)).all()
    total=allowed.sum(0)
    y=np.where(allowed[:,:,None],truth,0.).astype(float)
    count=y.sum(0)
    valid=(count>0)&(count<total[:,None])&(total[:,None]>=K)
    rate=(count+.5)/(total[:,None]+1.)
    mean=(allowed.T@x)/np.maximum(1,total[:,None])
    gram=(allowed.T.astype(float)@((x[:,:,None]*x[:,None,:]).reshape(n,-1))).reshape(m,r,r)
    centered=gram-total[:,None,None]*mean[:,:,None]*mean[:,None,:]
    precision=centered[:,None]*((rate*(1.-rate))[:,:,None,None])+np.eye(r)*RIDGE
    def solve(labels):
        z=(labels.reshape(n,-1).T@x).reshape(m,k,r)-count[:,:,None]*mean[:,None,:]
        return np.linalg.solve(precision,z[...,None])[...,0]
    swapped=y.copy()
    for j in range(m):
        i=np.flatnonzero(allowed[:,j])
        if len(i):swapped[i,j]=np.roll(y[i,j],len(i)//2,axis=0)
    return rate,valid,mean,solve(y),solve(swapped)


def estimate(x,y,allowed,u):
    rate,valid,mean,true,sham=coefficients(x,y,allowed)
    def predict(beta):
        change=(u@beta.reshape(-1,u.shape[1]).T).reshape(len(u),*valid.shape)
        change-=(beta*mean[:,None,:]).sum(-1)
        return expit(change+logit(rate))
    return {k:np.where(valid,v,np.nan)for k,v in
         ((TRAINED,predict(true)),(AVERAGE,np.broadcast_to(rate,(len(u),*rate.shape))),(MISPAIRED,predict(sham)))}


def produce(z,views):
    first,unique=prepare(z)
    n,m,k=z['y'].shape;b=len(views)
    assert first.shape==(n,b)and (z['when']<z['time'][:,None]).all()
    pred={k_:np.full((n,b,m,k),np.nan,dtype=np.float32)for k_ in AXES}
    history=np.zeros(n,np.int64);steps=[]
    start=0
    while start<n:
        at=int(z['time'][start]);end=n if at>z['due'].max()else min(n,start+UNIT)
        seen=unique&(z['due']<at)
        seen_rows=seen.any(1)
        assert not seen_rows[start:].any()
        history[start:end]=int(np.max(z['due'][seen],initial=0))
        for j,view in enumerate(views):
            ask=np.flatnonzero(first[start:end,j])+start
            rows=np.flatnonzero(first[:,j]&seen_rows)
            if not len(ask)or len(rows)<K:continue
            assert np.max(z['when'][rows,j])<at and not np.intersect1d(rows,ask).size
            x,u=design(view[rows],view[ask])
            output=estimate(x,z['y'][rows],seen[rows],u)
            for a in AXES:pred[a][ask,j]=output[a]
        steps.append(dict(start=start,end=end,clock=at,through=int(history[start]),witnesses=int(seen.sum()),
                 reports=int(first[start:end].sum()),forecasts=int(np.isfinite(pred[TRAINED][start:end]).sum())))
        start=end
    assert (history<z['time']).all()
    ok=np.isfinite(pred[TRAINED])
    assert not ok[~first].any()
    for a in AXES:
        assert np.array_equal(np.isfinite(pred[a]),ok)and np.all((pred[a][ok]>=0.)&(pred[a][ok]<=1.))
    return pred|dict(first=first,through=history),steps


def audit(z,d,t):
    # Each date counts once per kind and event in all three diagnostics.
    out=[]
    for key in dict.fromkeys(z['kind']):
        same=(z['on'][:,None]==np.arange(len(z['entities']))[None])
        for match in (False,True):
            mask=(z['kind']==key)[:,None]&(same==match)
            for e,txt in enumerate(z['events']):
                valid=(np.isfinite(d[TRAINED][:,:,:,e])&mask[None]&(z['due'][:,None,:]>0))
                i,j,k=np.nonzero(valid)
                if not len(i):continue
                y=z['y'][i,k,e]
                assert np.isin(y,(0,1)).all()and (d['through'][i]<z['time'][i]).all()
                w=1./np.bincount(i)[i]
                metrics={a:float(np.average((d[a][i,j,k,e]-y)**2,weights=w))for a in AXES}
                out.append(dict(panel=t,source=key,same=int(match),event=e,statement=txt,rows=len(y),
                         dates=len(np.unique(i)),**metrics))
    return out


def file(t):return STAGE/(anchor(t)+'.json')
def asset(t):return VAULT/(anchor(t)+'.npz')


def cfg(t):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),region=anchor(t),scope=scope(t).tolist(),
        archive=sha(receipt(calendar(t))),unit=UNIT,ridge=RIDGE,minimum=K,cut=stop(calendar(t)),
        modules=[sha(Path(q.__file__))for q in (value_recordpanel,value_witnessmodel)],
        rank=sha(Path(__import__('value_casehistory').__file__)))


def train(t):
    tic=monotonic();f=file(t);spec=cfg(t)
    assert anchor(t)==t
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        z,x=inputs(t)
        d,rows=produce(z,x)
        stats=audit(z,d,t)
        state={k:v for k,v in z.items()if k not in ('y','due','witness')}
        write_file(asset(t),state|d)
        publish(f,dict(spec=spec,data=sha(asset(t)),phases=table(f.with_suffix('.csv'),rows),stats=stats,
              total=int(np.isfinite(d[TRAINED]).sum()),utc=utc(),seconds=monotonic()-tic))
    r=read(f)
    assert r['spec']==spec and r['data']==sha(asset(t))and r['phases']==sha(f.with_suffix('.csv'))
    print(utc(),t,r['total'],round(r['seconds'],2),flush=True)
    return r


@lru_cache(6)
def _store(t):
    assert file(t).exists()
    train(t)
    with np.load(asset(t),allow_pickle=False)as z:return dict(z)


def archive(t):return _store(anchor(t))


if __name__=='__main__':
    ArgumentParser().parse_args()
    for group in regions():train(group[0])
