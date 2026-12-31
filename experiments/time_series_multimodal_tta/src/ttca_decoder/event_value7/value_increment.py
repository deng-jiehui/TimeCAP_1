"""Estimate separate action values for querying, accepting a revision, and using new information."""
from value_data import (OUT,TASKS,SEEDS,SETUP,DAY,SEED,np,read,sha,Path,publish,table,training,utc,
           lru_cache,ArgumentParser,monotonic,Counter)
from value_panel import batch,marker,posterior,PROMPTS,TEXT,TITLE
from value_contrast import logcontrast,condition
from value_memory import lookup,TAU
from value_check import brier
from value_moments import fit_ensemble,pre_action,BEFORE,post_action
from collections import defaultdict

# Locked exploratory parameters of the contrast, chosen on the middle training interval only.
WEIGHT=.125
FIELDS=('current','absolute','fresh','over_auto','move','distance','decision')
FOLDER=OUT/'policies/increment'
LOG=FOLDER/'feedback'
OPTIONS=tuple(range(len(PROMPTS)))
ROLES=('no action','time','document','query')
EPS=1.e-12


def attributable(z,y,action):
    """Evaluate at the same forecast and same historical offset; never compare to another timestamp."""
    p=z['p']
    n=len(y)
    found,bias,news,lag=lookup(z,np.full_like(z['pred'],action))
    usable=found & (news!=0.).any(-1)
    base_loss=brier(p,y)
    current=condition(p,news,TAU)
    stale=condition(p,bias,TAU)
    mixed=condition(p,bias+WEIGHT*(news-bias),TAU)
    mixed=np.where(usable[...,None],mixed,p)
    flow=current-p
    residual=np.eye(p.shape[-1])[y]-p
    g=np.sum(flow*residual,axis=-1)
    h=np.sum(flow*flow,axis=-1)*.5
    np.testing.assert_allclose(g-h,base_loss-brier(current,y),rtol=0.,atol=1.e-12)
    # F1 decision utility under the existing causal decoder. Use the same history for both decisions.
    by_class=z['off']+z['slope']*np.eye(p.shape[-1])[y]
    x=np.take_along_axis(by_class,posterior(z,current)[...,None],axis=-1)[...,0]
    prev=np.take_along_axis(by_class,z['pred'][...,None],axis=-1)[...,0]
    decision=(x-prev)/np.maximum(EPS,np.mean(z['slope'],axis=-1))
    return np.stack([g-h,base_loss-brier(mixed,y),np.where(usable,brier(stale,y)-brier(mixed,y),0.),
                np.zeros((len(SEEDS),n)),g,h,decision],axis=-1).mean(0)


def reward(z,y):
    values=np.stack([attributable(z,y,j)for j in OPTIONS],axis=1)
    values[:,:,3]=values[:,:,0]-values[:,:2,0].mean(1,keepdims=True)
    assert np.isfinite(values).all()
    return values


def pre_inputs(z):
    return pre_action({k:z[k]for k in BEFORE})


def post_inputs(z):
    b,h=z[TEXT],z[TITLE]
    p=z['p'].mean(0)
    obs=post_action(z,TEXT)
    prior=post_action(z,TITLE)
    lr=logcontrast(b,h)
    pos=np.broadcast_to(p.argmax(-1)[:,None,None],(*b.shape[:2],1))
    projection=np.take_along_axis(lr,pos,axis=-1)[:,:,0]
    q=condition(p[:,None],lr,TAU)
    delta=q-p[:,None]
    # All used statements derive from one retrieved article and its content-free control.
    features=[projection,np.max(lr,-1),np.min(lr,-1),np.linalg.norm(lr,axis=-1),lr[:,:,0],lr[:,:,-1],
        (p[:,None,:]*lr).sum(-1),np.max(q,-1),np.max(delta,-1),np.min(delta,-1),
        np.linalg.norm(delta,axis=-1),q.argmax(-1)==p.argmax(-1)[:,None],
        np.take_along_axis(delta,pos,axis=-1)[:,:,0],np.sum(abs(b-h),axis=-1),
        np.sum(h[:,:,:-1],axis=-1)-np.sum(b[:,:,:-1],axis=-1)]
    return np.concatenate((obs,prior[:,:,15:],np.stack(features,axis=-1)),axis=-1)


def observed(stage,t,when):
    """Slice observations and labels to the same already resolved prefix, without creating folds."""
    assert stage in ('fit','cal')
    z=batch(t,stage)
    mask=z['end']<when
    if not mask.any():return None
    x={k:(a[:,mask]if k in ('p','off','slope','pred')else a[mask])for k,a in z.items()}
    assert np.max(x['end'])<when
    y=training(t)[x['ix']]
    return x,y


@lru_cache(3)
def population(stage,when):
    assert stage in ('cal','review')
    earlier=['fit'] if stage=='cal' else ['fit','cal']
    rows=defaultdict(list)
    for s in earlier:
        for t in read(SETUP)['eligible']:
            pair=observed(s,t,when)
            if pair is None:continue
            z,y=pair
            identity=z['passage_id']
            unique=np.array([[bool(k) and k not in ids[:j] for j,k in enumerate(ids)]for ids in identity])
            for key,val in dict(pre=pre_inputs(z),post=post_inputs(z),target=reward(z,y),unique=unique,
                 task=np.repeat(t,len(y)),end=z['end'],ids=z['ids']).items():rows[key].append(val)
    all_={k:np.concatenate(xs)for k,xs in rows.items()}
    assert np.max(all_['end'])<when and len(set(all_['ids']))==len(all_['ids'])
    return all_


def learn(stage,when,seed,noise=False):
    x=population(stage,when)
    n,a=x['unique'].shape
    targets=x['target']
    if noise:
        order=np.arange(n)
        rng=np.random.default_rng(seed)
        for t in np.unique(x['task']):
            i=np.flatnonzero(x['task']==t)
            order[i]=rng.permutation(i)
        targets=targets[order]
    pre=fit_ensemble(x['pre'].reshape(n*a,-1),targets.reshape(n*a,-1),seed)
    u=x['unique']
    weight=np.broadcast_to(1./np.maximum(1,u.sum(1))[:,None],(n,a))
    post=fit_ensemble(x['post'][u],targets[u],seed,weight[u])
    return pre,post


def estimates(z,heads):
    prior,after=heads
    def infer(reg,x):return reg.predict(x.reshape(-1,x.shape[-1])).reshape(*x.shape[:2],len(FIELDS))
    return infer(prior,pre_inputs(z)),infer(after,post_inputs(z))


def summarize(stage):
    start=monotonic()
    assert stage in ('cal','fit')
    dst=LOG/stage
    if (dst/'complete.json').exists():return
    rows=[]
    for t in TASKS:
        z=batch(t,stage)
        y=training(t)[z['ix']]
        r=reward(z,y)
        a=pre_inputs(z);b=post_inputs(z)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        for j,label in enumerate(PROMPTS):
            for i,name in enumerate(FIELDS):
                v=r[:,j,i]
                rows.append(dict(task=t,proposal=label,objective=name,n=len(v),
                   benefit=int((v>EPS).sum()),harm=int((v<-EPS).sum()),null=int((abs(v)<=EPS).sum()),
                   mean=float(v.mean()),sd=float(v.std(ddof=1))))
    for name in FIELDS:
        print(stage,name,' '.join('%s=%+.6f'%(l,np.mean([r['mean']for r in rows
               if r['proposal']==l and r['objective']==name])) for l in PROMPTS))
    publish(dst/'complete.json',dict(code=sha(Path(__file__)),inputs=sha(marker(stage)),
                table=table(dst/'summary.csv',rows),tau=TAU,fresh=WEIGHT,utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('fit','cal'))
    summarize(p.parse_args().stage)
