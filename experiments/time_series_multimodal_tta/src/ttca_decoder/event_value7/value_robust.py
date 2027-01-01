"""Learn which signed answers have reduced loss in every consecutive, settled part of training."""
from value_reroute import (SEED,SEEDS,TASKS,ROOT,OUT,Path,sha,read,publish,table,digest,Counter,np,monotonic,
         utc,lru_cache,ArgumentParser,topics,DEPLOY,load,slot,KINDS,token,VERSION,opinions,newest,effects,
         record_ids,condition,posterior,absent,strict,freeze,review_calibration,phases,EPS,training,mark,pick,
         result,limit,priors,possible,context,policy,MIN)
from value_semantic import prices,semantic,TRIAL as PARENT
from value_transfer import stamp, CAP
from value_data import vote
from value_trials import save_npz
from value_widen import store
from collections import defaultdict
import value_reroute,value_semantic,value_transfer

BASE=ROOT/'chronological'
PERIODS=3
VIEWS=('domestic','peers','common')
MODES=('full','positive','center','net','move','variance','proper','shuffle','within')


def trace(z,shift,y,active):
    # Derivative of the conditional log score evaluated at the unedited probabilities.
    p=z['p'].mean(0)
    target=np.eye(p.shape[-1])[y]
    raw=shift-shift.mean(-1,keepdims=True)
    raw=np.where(active[...,None],raw,0.)
    residual=target-p
    reward=raw*residual[:,None]
    # Decomposition in a gauge with zero prior-weighted mean.
    center=raw-(raw*p[:,None]).sum(-1,keepdims=True)
    component=center*residual[:,None]
    impulse=(center**2)*p[:,None]
    joint=impulse.sum(-1)
    q=condition(z['p'][:,:,None],raw)
    y0=target[None,:,None,:]
    loss=.5*((z['p'][:,:,None]-y0)**2-(q-y0)**2).sum(-1).mean(0)
    correct=vote(z['pred'],p.shape[-1])==y
    pred=(z['off'][:,:,None]+z['slope'][:,:,None]*q).argmax(-1)
    after=vote(pred,p.shape[-1])==y[:,None]
    assert not np.any(abs(loss[~active])>0.)
    # Give zero shifts no credit. For the placebo, withhold all within-block measurement variation.
    avg=(raw.sum(0)/np.maximum(1.,active.sum(0)[:,None]))
    within=((raw-avg)*residual[:,None]*active[:,:,None]).sum(-1)
    out=dict(full=reward.sum(-1),proper=loss,variance=joint,within=within,
         move=after.astype(float)-correct[:,None].astype(float),presence=active.astype(float))
    for name,signal,value in [('positive',raw,reward),('center',center,component),('cost',center,impulse)]:
        out[name]=np.stack([value*(signal<0),value*(signal>0)],axis=-1)
    return {k:v.sum(0)for k,v in out.items()}


def blocks(t,s,phase):
    z,_,_,d,m=effects(t,phase)
    ids=record_ids(d,m)
    cutoff=min(limit(t,s),limit(t,'cal')if phase=='fit'else limit(t,s))
    valid=np.flatnonzero(z['end']<cutoff)
    clocks=np.unique(z['times'][valid])
    groups=np.array_split(clocks,PERIODS)
    items=topics(t,s)
    pos=np.column_stack([newest(d,ids[tuple(row['key'])],len(z['ix']))for row in items])
    good=pos>=0
    out=defaultdict(list)
    joins=[];k=z['p'].shape[-1]
    for section in groups:
        ix=valid[np.isin(z['times'][valid],section)]
        y=training(t)[z['ix'][ix]]
        subset={key:z[key][:,ix]for key in ('pred','p','slope','off')}
        joins.append(dict(n=len(ix),end=int(z['end'][ix].max()),start=int(min(section)),
                       cutoff=int(cutoff),counts=np.bincount(y,minlength=k).tolist()))
        for model in VIEWS:
            delta=m[model][pos[ix]]
            test=trace(subset,delta,y,good[ix])
            for col,val in test.items():out[model+'_'+col].append(val)
            if model=='domestic':
                shuffled=np.random.default_rng(SEED).permutation(y)
                out['domestic_shuffle'].append(trace(subset,delta,shuffled,good[ix])['full'])
    assert all(a['end']<cutoff for a in joins)
    assert sum(a['n']for a in joins)==len(valid)
    return {k:np.stack(v)for k,v in out.items()},joins


def note(t,s):return BASE/s/(t+'.json')


def config(t,s):
    return dict(steps=PERIODS,code=sha(Path(__file__)),prices=sha(mark(PARENT,s)),
       sources=[sha(stamp(p))for p in phases(s)],discussion=sha(token(t,s)),seed=SEED,seeds=list(SEEDS),
       task=t,stage=s,readers=list(VIEWS),parents=[sha(Path(m.__file__))for m in
                  (value_reroute,value_semantic,value_transfer)])


def collect(t,s):
    dest=note(t,s);f=dest.with_suffix('.npz')
    cfg=config(t,s)
    if not dest.exists():
        assert not (OUT/'frozen.json').exists()
        tic=monotonic()
        r=[blocks(t,s,p)for p in phases(s)]
        data={k:np.concatenate([d[0][k]for d in r])for k in r[0][0]}
        periods=[a for d in r for a in d[1]]
        result=store(f,data)
        publish(dest,dict(spec=cfg,hash=result,blocks=periods,utc=utc(),seconds=monotonic()-tic))
    meta=read(dest)
    assert meta['spec']==cfg and sha(f)==meta['hash']
    print(utc(),t,len(meta['blocks']),round(meta['seconds'],1))


@lru_cache(14)
def history(t,s):
    dest=note(t,s);f=dest.with_suffix('.npz')
    meta=read(dest)
    assert meta['spec']==config(t,s) and sha(f)==meta['hash']
    assert all(a['end']<limit(t,s)for a in meta['blocks'])
    with np.load(f,allow_pickle=False)as stream:data=dict(stream)
    eligible=np.all(np.sum([u['counts']for u in meta['blocks']],axis=0)>0)
    return data,eligible


def learn(t,s,rule,required='one'):
    a,eligible=history(t,s)
    def values(name):
        v=a['domestic_'+name]
        if required=='one':return v
        assert name!='shuffle'
        available=[a[k+'_variance'].max(0)>EPS for k in VIEWS]
        stack=np.stack([a[k+'_'+name]for k in VIEWS])
        ok=np.array(available).reshape(len(VIEWS),1,len(available[0]),*([1]*(stack.ndim-3)))
        return np.min(np.where(ok,stack,np.inf),axis=0)
    count=a['domestic_presence']
    present=(count.sum(0)>=MIN)&(count.min(0)>0.)&eligible
    k=a['domestic_center'].shape[2]
    gate=np.ones((len(present),k,2))
    signal=values('full')
    if rule in ('full','within','proper','shuffle'):
        signal=values(rule)
        good=signal.min(0)>EPS
        gate*=good[:,None,None]
    elif rule in ('center','positive'):
        x=values(rule)
        gate=(x.min(0)>EPS).astype(float)
        signal=(x*gate[None]).sum((-1,-2))
    elif rule=='net':
        x=signal-.5*a['domestic_variance']
        gate*=(x.min(0)>EPS)[:,None,None]
        signal=x
    elif rule=='variance':
        # Largest dose in [0,1] improving the local quadratic approximation in every period.
        factor=np.clip((signal/(a['domestic_variance']+EPS)).min(0),0.,1.)
        gate*=factor[:,None,None]
    elif rule=='move':
        x=values('move')
        ok=(x.min(0)>=0)&(x.sum(0)>0)
        gate*=ok[:,None,None]
    else:raise KeyError(rule)
    gate=np.where(present[:,None,None],gate,0.)
    score=np.where(gate.max((1,2))>EPS,np.maximum(EPS,signal.sum(0))/(1.+count.sum(0)),0.)
    assert np.isfinite(score).all()
    return gate,score


def modify(p,delta,gate,method):
    x=delta-delta.mean(-1,keepdims=True)
    if method=='center':x=x-(p*x).sum(-1,keepdims=True)
    w=np.where(x<0,gate[...,0],gate[...,1])
    q=w*x
    # Remove an irrelevant constant. Preserve the original scores for a full unmodified answer.
    q=q-q.mean(-1,keepdims=True)
    q=q/np.maximum(1.,np.abs(q).max(-1,keepdims=True)/CAP)
    return np.where((w==1.).all(-1,keepdims=True),delta,q)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    s=p.parse_args().stage
    for t in TASKS:collect(t,s)
