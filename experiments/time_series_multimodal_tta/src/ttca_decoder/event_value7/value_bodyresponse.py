"""Learn a single response to the actual text. Deliberately blind to query, score, position and author."""
from value_meaningterms import (INITIAL,SECOND,AUTO,MARGINAL,RAW,STANDARD,MECHANICAL,TRAIN,CLOSE,RUNS,
    OUT,TASKS,SEED,SEEDS,ROOT,SETUP,Path,read,sha,publish,monotonic,utc,digest,lru_cache,ArgumentParser,
    np,Counter,defaultdict,DIM,informative,state,checked,manifest,load,lookup,labels,signature,table,save_npz)
from value_actionloss import REGULARIZATION,MAXIMUM,START,TRAIN_WIDTH,EPSILON,UNIT,condition,partitions
from value_conditionedvoice import prior
from value_linecredit import value_ as evaluate,direction,consent,LEARN
from value_assimilate import RIDGE
from value_purchases import ENOUGH
import value_meaningterms,value_actionloss,value_linecredit
from scipy.linalg import solve

READERS=ROOT/'response'
CONFIG=READERS/'complete.json'


def historical(t):
    rows,d=checked(INITIAL,t,TRAIN)
    z,ix,y=prior(t)
    np.testing.assert_array_equal(d['ix'],z['ix'])
    assert max(z['end'][ix])<min(state(t,CLOSE)['times'])
    # Only the automatic policies' archive returns enter reader fitting. Distinct returned texts
    # on a date share a total weight of one, including after adding synonyms or duplicate plans.
    return z,ix,y,rows,d['result']


def training_data(keys,plans,hist):
    copies=[];dates=[];weights=[]
    for i in hist:
        row=keys[i,plans]
        valid=np.unique(row[row>=0])
        if not len(valid):continue
        copies.extend(valid);dates.extend([i]*len(valid));weights.extend([1./len(valid)]*len(valid))
    return np.array(copies,int),np.array(dates,int),np.array(weights)


def ids(rows):
    return np.asarray([i for i,r in enumerate(rows)if r['author']in AUTO],int)


def codes(d,j):
    h=np.full(j.shape,-1,np.int32)
    ok=j>=0
    h[ok]=d['keys'][lookup(d,j[ok])]
    return h


def fit(z,hist,y,items,keys,matrix):
    # Remove the predictable response using only routine probabilities from the earlier window.
    p=z['p'].mean(0)
    c=condition(p)
    u,i,w=training_data(keys,ids(items),hist)
    width=matrix.shape[-1];k=p.shape[-1]
    if len(np.unique(i))<ENOUGH:
        return dict(beta=np.zeros((width,k)),mean=np.zeros((c.shape[-1],width)),n=np.array(0))
    assert np.min(y[i])>=0
    x=matrix[u].astype(np.float64)
    gram=c[i].T@(w[:,None]*c[i])
    penalty=np.diag([0.]+[REGULARIZATION]*(len(gram)-1))
    b=solve(gram+penalty,c[i].T@(x*w[:,None]),assume_a='pos')
    # Center exactly after shrinkage so a constant response cannot relearn a task offset.
    b[0]+=w@(x-c[i]@b)/w.sum()
    v=x-c[i]@b
    error=np.eye(k)[y[i]]-p[i]
    grad=v.T@(error*w[:,None])
    # Scalar expected curvature on the K-1 dimensional logit subspace, one regularized step.
    curvature=(1.-(p[i]**2).sum(1))/(k-1)
    h=v*np.sqrt(w*curvature)[:,None]
    if len(h)<width:
        projected=solve(h@h.T+RIDGE*np.eye(len(h)),h@grad,assume_a='pos')
        beta=(grad-h.T@projected)/RIDGE
    else:beta=solve(h.T@h+RIDGE*np.eye(width),grad,assume_a='pos')
    beta-=beta.mean(-1,keepdims=True)
    return dict(beta=beta,mean=b,n=np.array(len(np.unique(i))))


def evaluate_keys(params,p,slots,matrix):
    delta=np.zeros((*slots.shape,p.shape[1]))
    i,j=np.where(slots>=0)
    if len(i):
        base=condition(p)@params['mean']@params['beta']
        unique,back=np.unique(slots[i,j],return_inverse=True)
        change=(matrix[unique]@params['beta'])[back]-base[i]
        delta[i,j]=change/np.maximum(1.,np.max(abs(change),axis=1,keepdims=True)/MAXIMUM)
    assert np.isfinite(delta).all()and np.all(np.abs(delta)<=MAXIMUM+EPSILON)
    assert not delta[slots<0].any()
    return delta


def histories(t):
    z,ix,y,rows,j=historical(t)
    d=load(TRAIN);codes_=codes(d,j)
    pack={};intervals=[]
    for n,(hist,at)in enumerate(partitions(z,ix)):
        cutoff=min(z['times'][at]);last=max(z['end'][hist])
        assert last<cutoff and not set(hist)&set(at)
        obj=fit(z,hist,y,rows,codes_,d['X'])
        h='b'+str(n)+'_'
        pack.update({h+k:v for k,v in obj.items()})
        pack[h+'idx']=at
        intervals.append(dict(first=int(cutoff),latest=int(last),n=int(obj['n']),size=len(at)))
    last=fit(z,ix,y,rows,codes_,d['X']);pack.update(last)
    return pack,intervals


def config():
    return dict(seed=SEED,seeds=list(SEEDS),script=sha(Path(__file__)),opportunities=sha(manifest(INITIAL,TRAIN)),
         responses=sha(labels(TRAIN)),original=sha(SETUP),regularization=REGULARIZATION,ridge=RIDGE,
         cap=float(MAXIMUM),width=UNIT,minimum=ENOUGH,fit_authors=list(AUTO),
         code=[sha(Path(m.__file__))for m in (value_meaningterms,value_actionloss,value_linecredit)])


def main():
    tic=monotonic();cfg=config()
    if CONFIG.exists():assert read(CONFIG)['spec']==cfg;return
    files={}
    for t in TASKS:
        if t not in informative():continue
        f=READERS/(t+'.json');r=f.with_suffix('.npz')
        if not f.exists():
            pack,periods=histories(t)
            save_npz(r,**pack)
            publish(f,dict(spec=cfg,file=sha(r),blocks=periods,n=int(pack['n'])))
        x=read(f)
        assert x['spec']==cfg and x['file']==sha(r)
        files[t]=sha(f)
        print(utc(),t,len(x['blocks']),x['n'],round(monotonic()-tic,2),flush=True)
    publish(CONFIG,dict(spec=cfg,files=files,seconds=monotonic()-tic,utc=utc()))


@lru_cache(7)
def model(t):
    f=READERS/(t+'.json');r=f.with_suffix('.npz');x=read(CONFIG)
    assert x['spec']==config() and x['files'][t]==sha(f)and read(f)['file']==sha(r)
    with np.load(r,allow_pickle=False)as z:return dict(z)


def snapshot(pack,n):
    h='b'+str(n)+'_'
    return {k[len(h):]:q for k,q in pack.items()if k.startswith(h)}


def apply(t,s,j):
    z=state(t,s);d=load(s)
    assert len(z['ix'])==len(j)
    return evaluate_keys(model(t),z['p'].mean(0),codes(d,j),d['X'])


def experience(t,j):
    z,ix,y=prior(t);p=z['p'].mean(0)
    d=load(TRAIN);keys=codes(d,j)
    records=[];pack=model(t)
    for n,(hist,at)in enumerate(partitions(z,ix)):
        params=snapshot(pack,n)
        np.testing.assert_array_equal(at,params['idx'])
        assert max(z['end'][hist])<min(z['times'][at])
        delta=evaluate_keys(params,p[at],keys[at],d['X'])
        reward,net=evaluate(z,at,delta,y)
        active=(abs(delta)>EPSILON).any(-1)
        records.append(dict(ix=at,p=p[at],active=active,direction=direction(p[at],delta),
           brier=reward,net=net,reported=keys[at]>=0,first=z['times'][at],mature=z['end'][at],
           available=np.full(len(at),max(z['end'][hist]))))
    h={k:np.concatenate([r[k]for r in records])for k in records[0]}
    h['allow']=consent(h,LEARN)
    return h


if __name__=='__main__':ArgumentParser().parse_args();main()
