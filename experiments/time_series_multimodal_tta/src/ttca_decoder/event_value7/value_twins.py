"""Estimate the contribution of a passage by comparing settled cases with similar prior forecasts."""
from value_extract import (directory,COMPLETE,ROOT,OUT,Path,sha,digest,read,publish,table,utc,SEED,PARTS,
                           defaultdict,Counter,lru_cache,monotonic,np)
from value_last import (limit,before,training,source_free,condition,revision,posterior,receipt,phases,basis,batch)
from value_data import (SEEDS,SPEC,TASKS,SETUP,save_npz,ArgumentParser)
from value_changes import MIN,REG,center
from value_check import brier,metrics
from value_opening import BASE
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
import value_last,value_changes

FOLDER=ROOT/'conditional'
KINDS=('level','residual','contrast')
BAND=12.
EPS=1.e-9


def standard(a,b):
    """Keep only columns supported in settled cases; explicit missing data never mean zero rainfall."""
    counts=Counter(k for row in a for k in row)
    keys=sorted(k for k,v in counts.items() if v>=MIN)
    if not keys:return None
    def raw(rows):
        return np.asarray([[v.get(k,np.nan)for k in keys]for v in rows],float)
    x,u=raw(a),raw(b)
    mu=np.nanmean(x,0);sd=np.nanstd(x,0)
    keep=sd>1.e-7
    if not np.any(keep):return None
    def transform(x):
        values=(x[:,keep]-mu[keep])/sd[keep]
        ok=np.isfinite(values)
        z=np.clip(np.nan_to_num(values),-3.,3.)
        parts=[z,abs(z),(x[:,keep]>0.)*ok,ok.astype(float)]
        return np.column_stack(parts),ok.any(1)
    z,_=transform(x)
    v,known=transform(u)
    avg=z.mean(0)
    size=np.sqrt(max(EPS,np.var(z,0).sum()))
    return (z-avg)/size,(v-avg)/size,known,[k for k,ok in zip(keys,keep)if ok]


def fit(x,p,y,weight,reg=REG):
    logp=np.log(np.maximum(p,EPS))
    n,k=p.shape
    one=np.eye(k)[y]
    def loss(theta):
        w=theta.reshape(-1,k)
        values=logp+x@w
        marginal=logsumexp(values,1)
        deviance=marginal-values[np.arange(n),y]
        grad=np.exp(values-marginal[:,None])-one
        return weight@deviance+.5*reg*theta@theta,((x.T*weight)@grad+reg*w).ravel()
    model=minimize(loss,np.zeros(x.shape[1]*k),jac=True,method='L-BFGS-B',options={'ftol':1.e-11,'maxiter':500})
    assert model.success,model.message
    return model.x.reshape(-1,k)


def smooth(query,history,weights):
    u=query@history.T
    dist=(query**2).sum(1)[:,None]+(history**2).sum(1)-2*u
    a=np.exp(-BAND*dist.clip(min=0.))*weights[None]
    return a/a.sum(1,keepdims=True)


def paired(x,p,y,w,v,q):
    """Within each settled outcome, subtract peer expectations conditioned on the prior.
    Predict with the same contrast against the settled library. Current outcomes are never peers."""
    hist=np.sqrt(p)
    a=smooth(hist,hist,w)
    b=smooth(np.sqrt(q),hist,w)
    # Leaving a row in its own neighborhood only shrinks its contrast. Do not divide sparse cells by zero.
    dx=x-a@x
    dy=np.eye(p.shape[-1])[y]
    # The offset is identical for all reports evaluated at the same new state.
    dc=v-b@x
    off=a@dy
    off=(off+1./len(x))/(1.+p.shape[1]/len(x))
    return center(dc@fit(dx,off,y,w))


def predict(train,p,y,weights,present,prior):
    pair=standard(train,present)
    if pair is None:return
    x,z,observed,fields=pair
    k=prior.shape[-1]
    freq=np.bincount(y,weights=weights,minlength=k)+1.
    base=np.broadcast_to(freq/freq.sum(),p.shape)
    raw=fit(x,base,y,weights)
    estimate=fit(x,p,y,weights)
    a=basis(p);b=basis(prior)
    mu=np.linalg.solve((a.T*weights)@a+np.diag([0.]+[2.]*(a.shape[1]-1)),(a.T*weights)@x)
    table_=dict(level=center(z@raw),residual=center((z-b@mu)@estimate),
                contrast=paired(x,p,y,weights,z,prior))
    for v in table_.values():
        v[~observed]=0.
        assert np.isfinite(v).all()and v.shape==prior.shape
    return dict(**table_,observed=observed),fields


@lru_cache(55)
def load(t,stage):
    z=batch(t,stage)
    book=directory()
    out=defaultdict(list)
    for i,uid in enumerate(z['ids']):
        for label,refs in book['index'][uid].items():
            for ref in refs:
                row=book['facts'][ref]
                assert row['kind']==label and row['time']<z['times'][i]
                out[label].append((i,ref))
    return dict(out)


def histories(t,stage):
    """Within a single target period give all available readings together weight at most one."""
    cutoff=limit(t,stage)
    out=defaultdict(list)
    used=defaultdict(set)
    for task in read(SETUP)['eligible']:
        if SPEC[task]['classes']!=SPEC[t]['classes']:continue
        for phase in (('fit',)if stage=='fit'else phases(stage)):
            z=batch(task,phase)
            if z['end'].min()>=cutoff:continue
            valid=np.flatnonzero(z['end']<cutoff)
            ys=training(task)[z['ix'][valid]]
            targets=dict(zip(valid,ys))
            for name,rows in load(task,phase).items():
                group=defaultdict(list)
                for i,key in rows:
                    if i not in targets or (task,key)in used[name]:continue
                    used[name].add((task,key))
                    group[i].append(key)
                for i,keys in group.items():
                    uid=z['ids'][i]
                    for key in keys:
                        out[name].append((key,z['p'][:,i].mean(0),targets[i],1./len(keys),uid,z['end'][i]))
    return out


def model(t,stage,name,sample,entries):
    book=directory()['facts']
    keys,p,y,w,ids,ends=zip(*sample)
    if len(set(ids))<MIN:return
    z=batch(t,stage)
    start=before(t,stage)
    cases=[(i,k)for i,k in entries if i>=start]
    if not cases:return
    ix,refs=zip(*cases)
    idx=np.array(ix)
    prior=z['p'][:,idx].mean(0)
    assert max(ends)<limit(t,stage)<=z['times'][idx].min()
    rows=[book[key]for key in refs]
    result=predict([book[k]['fields']for k in keys],np.stack(p),np.array(y),np.array(w),
                   [r['fields']for r in rows],prior)
    if result is None:return
    values,names=result
    assert len(set(cases))==len(cases) and np.isclose(sum(w),len(set(ids)))
    meta=dict(labels=names,settled=len(set(ids)),examples=len(keys),earliest=int(z['times'][idx].min()),
              latest=int(max(ends)),training=digest(list(zip(ids,keys))),article=digest(list(refs)))
    views=dict(ids=z['ids'][idx],i=idx-start,ref=refs,when=[r['time']for r in rows],**values)
    return views,meta


def receipt_for(stage):return FOLDER/stage/'complete.json'


def signature(stage):
    return dict(claims=sha(COMPLETE),forecast=sha(SETUP),base=sha(receipt(stage)),code=sha(Path(__file__)),
             ridge=REG,floor=MIN,band=BAND,seed=SEED,training_seeds=list(SEEDS),stage=stage,
             upstream=[sha(Path(m.__file__))for m in (value_last,value_changes)])


def run(stage):
    dest=receipt_for(stage)
    cfg=signature(stage)
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    tic=monotonic()
    all_={}
    for t in TASKS:
        archive=histories(t,stage)
        record={}
        for name,rows in load(t,stage).items():
            if not archive.get(name):continue
            out=model(t,stage,name,archive[name],rows)
            if not out:continue
            d,params=out
            f=dest.parent/t/(digest(name)[:16]+'.npz')
            if f.exists():
                with np.load(f,allow_pickle=False)as a:
                    for k,v in d.items():np.testing.assert_array_equal(a[k],v)
                stamp=sha(f)
            else:stamp=save_npz(f,**d)
            record[name]=dict(params,path=f.name,sha=stamp)
        all_[t]=record
        print(utc(),stage,t,len(record),'families',round(monotonic()-tic,1))
    publish(dest,dict(spec=cfg,tasks=all_,utc=utc(),seconds=monotonic()-tic))


@lru_cache(26)
def readings(t,stage):
    dest=receipt_for(stage)
    d=read(dest)
    assert d['spec']==signature(stage)
    z=source_free(t,stage,BASE)
    out={}
    for label,info in d['tasks'][t].items():
        f=dest.parent/t/info['path']
        assert sha(f)==info['sha'] and info['latest']<z['times'].min()
        with np.load(f,allow_pickle=False)as a:x=dict(a)
        np.testing.assert_array_equal(z['ids'][x['i']],x['ids'])
        assert np.all(x['when']<z['times'][x['i']])
        out[label]=x
    return out


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=PARTS)
    run(parser.parse_args().stage)
