"""Train one conditional likelihood for ordered public releases on already resolved cases only."""
from value_updates import (note,records,reports,EDITION,CONTROL,CURRENT,BEFORE,REVISION,PAIR,CHANNELS,TASKS,
       OUT,SEEDS,SEED,SETUP,data,training,np,sha,Path,read,publish,digest,save_npz,batch,utc,monotonic,Counter,
       lru_cache,defaultdict,ArgumentParser,SPEC)
from value_panel import posterior
from value_schemas import basis,revision
from value_contrast import condition,center
from value_lessons import phases
from value_trials import absent,strict
from value_facttrial import prior
from value_check import brier
from scipy.special import logsumexp
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
import value_updates

DIR=CONTROL/'estimates'
REG=8.
MIN=32
EPS=1.e-8
VARIANTS=('direction','content','unexplained')


def domain(t,stage):
    end=batch(t,stage)['times'].min()
    return tuple(u for u in read(SETUP)['eligible'] if SPEC[t]['classes']==SPEC[u]['classes'] and
        batch(u,'fit')['end'].min()<end)


def vocab(stage,targets):
    # Public schemas available in the past. Do not learn which feeds are present in a held-out period.
    return sorted({name for t in targets for name in reports(t)})


def timeline(t,stage,source,idx):
    z=batch(t,stage)
    rec=records(t,source)
    if not rec:return None
    ix=z['ix'][idx]
    p=z['p'][:,idx].mean(0)
    assert (rec['times'][ix]<=z['times'][idx,None]).all()
    return dict(x=rec['values'][ix],p=p,ids=z['ids'][idx],clock=z['times'][idx],end=z['end'][idx],
                availability=rec['times'][ix],fields=rec['terms'])


def complete(x):
    present=np.isfinite(x)
    pairs=present.all(1)
    change=pairs&(abs(x[:,1]-x[:,0])>1.e-10)
    return pairs.any(1),change.any(1)


def history(t,stage,source,pool=True):
    until=int(batch(t,stage)['times'].min())
    chunks=[]
    for task in (domain(t,stage)if pool else (t,)):
        ledger=set()
        for part in phases(stage):
            z=batch(task,part)
            idx=np.flatnonzero(z['end']<until)
            sample=timeline(task,part,source,idx)
            if sample is None:continue
            assert np.all(sample['end']<until)
            ok,_=complete(sample['x'])
            ids=[]
            for j in np.flatnonzero(ok):
                cue=tuple(sample['availability'][j])
                if cue in ledger:continue
                ledger.add(cue)
                ids.append(int(j))
            if not ids:continue
            assert part in ('fit','cal')and (stage=='review' or part=='fit')
            labels=training(task)[z['ix'][idx[ids]]]
            chunks.append(dict(**{k:v[ids]for k,v in sample.items()if k!='fields'},fields=sample['fields'],y=labels))
    if not chunks:return None
    assert all(np.array_equal(v['fields'],chunks[0]['fields'])for v in chunks)
    u={k:np.concatenate([v[k]for v in chunks])for k in chunks[0]if k!='fields'}
    seq=np.argsort(u['clock'],kind='stable')
    assert u['end'].max()<until
    return dict(**{k:v[seq]for k,v in u.items()},fields=chunks[0]['fields'])


def raw(inputs,kind):
    b,x=inputs[:,0],inputs[:,1]
    dx=x-b
    if kind==CURRENT:return x
    if kind==BEFORE:return b
    if kind==REVISION:return dx
    if kind==PAIR:return np.column_stack((x,dx))
    raise ValueError(kind)


def inputs(a,b,kind):
    features=raw(a,kind)
    future=raw(b,kind)
    ok=np.isfinite(features).sum(0)>=MIN
    if not ok.any():return np.zeros((len(a),0)),np.zeros((len(b),0))
    x,u=features[:,ok],future[:,ok]
    scaler=StandardScaler().fit(x)
    variable=scaler.var_>EPS
    mass=np.sqrt(max(1,variable.sum()))
    def transform(v):
        t=scaler.transform(v)
        return np.clip(np.nan_to_num(t[:,variable]),-3.,3.)/mass
    return transform(x),transform(u)


def fit(x,y,p,reg):
    k=p.shape[-1]
    if x.shape[1]==0:return np.zeros((0,k))
    base=np.log(np.maximum(p,1.e-9))
    row=np.arange(len(y))
    def loss(theta):
        q=base+x@theta.reshape(-1,k)
        norm=logsumexp(q,axis=1)
        total=np.sum(norm-q[row,y])+.5*reg*(theta@theta)
        deriv=np.exp(q-norm[:,None])
        deriv[row,y]-=1.
        return total,(x.T@deriv).ravel()+reg*theta
    result=minimize(loss,np.zeros(k*x.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1.e-11})
    assert result.success,str(result.message)
    return result.x.reshape(-1,k)


def estimate(sample,query,reg=REG):
    labels=sample['y']
    p=sample['p'];size=p.shape[1]
    frequency=np.bincount(labels,minlength=size)+1.
    flat=np.broadcast_to(frequency/frequency.sum(),p.shape)
    x0=basis(p)
    a=np.linalg.solve(x0.T@x0+np.diag([0.]+[2.]*(x0.shape[1]-1)),x0.T)
    forecasts={}
    for mode in CHANNELS:
        x,other=inputs(sample['x'],query['x'],mode)
        r=fit(x,labels,p,reg)
        direct=fit(x,labels,flat,reg)
        forecasts[mode+'_direction']=center(other@direct)
        forecasts[mode+'_content']=center(other@r)
        forecasts[mode+'_unexplained']=center(other@r-basis(query['p'])@(a@(x@r)))
    return forecasts


def key(stage,pooled):return DIR/stage/('shared'if pooled else 'local')/'complete.json'


def contract(stage,pooled):
    return dict(code=sha(Path(__file__)),inputs=sha(note()),shared=pooled,phase=stage,lambda_l2=REG,
                 min_cases=MIN,train=list(phases(stage)),seed=SEED,seeds=list(SEEDS))


def run(stage,pooled=True):
    start=monotonic()
    file=key(stage,pooled)
    cfg=contract(stage,pooled)
    if file.exists():
        assert read(file)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    receipt={}
    for t in TASKS:
        entries={}
        z=batch(t,stage)
        for source in reports(t):
            y=history(t,stage,source,pooled)
            if y is None or len(y['y'])<MIN:continue
            x=timeline(t,stage,source,np.arange(z['pred'].shape[1]))
            assert np.array_equal(y['fields'],x['fields'])and y['end'].max()<x['clock'].min()
            predictions=estimate(y,x)
            paired,changed=complete(x['x'])
            f=file.parent/t/(digest(source)[:12]+'.npz')
            obj=dict(ids=x['ids'],observed=paired,active=changed,**predictions)
            if f.exists():
                with np.load(f,allow_pickle=False)as h:
                    for k,v in obj.items():np.testing.assert_array_equal(h[k],v)
                checksum=sha(f)
            else:checksum=save_npz(f,**obj)
            entries[source]=dict(n=len(y['ids']),latest=int(y['end'].max()),training=digest(y['ids'].tolist()),
                        sha=checksum,name=f.name)
        receipt[t]=entries
        print(utc(),t,len(entries),round(monotonic()-start,1))
    publish(file,dict(spec=cfg,tasks=receipt,seconds=monotonic()-start,utc=utc()))


@lru_cache(24)
def panel(t,stage,pooled=True):
    file=key(stage,pooled)
    item=read(file)
    assert item['spec']==contract(stage,pooled)
    matrix={}
    for source,v in item['tasks'][t].items():
        f=file.parent/t/v['name']
        assert v['latest']<int(batch(t,stage)['times'].min())and sha(f)==v['sha']
        with np.load(f,allow_pickle=False)as h:
            np.testing.assert_array_equal(h['ids'],batch(t,stage)['ids'])
            matrix[source]=dict(h)
    return matrix


def execute(z,bank,request,model,rate=1.,only_updates=True):
    """Requests were chosen without observing whether a change exists. A miss costs one request."""
    n=z['pred'].shape[1]
    question=np.broadcast_to(np.asarray(request,dtype=str),z['pred'].shape)
    sent=question!=''
    asked=np.full_like(z['pred'],-1)
    asked[sent]=len(bank)
    delta=np.zeros_like(z['p'])
    opened=np.zeros_like(sent)
    for j,(tag,records_)in enumerate(bank.items()):
        mask=(question==tag)
        asked[mask]=j
        hit=mask&records_['active'if only_updates else 'observed'][None,:]
        opened|=hit
        delta+=np.where(hit[:,:,None],records_[model],0.)
    use=opened&np.any(delta!=0,axis=-1)
    w=rate*use
    q=condition(z['p'],revision(z['p'],delta,rate),use.astype(float))
    item=dict(p=q,pred=posterior(z,q),asked=sent,request=asked,observed=opened,step=w)
    strict(z,item)
    return item


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    p.add_argument('--single',action='store_true')
    a=p.parse_args()
    run(a.stage,not a.single)
