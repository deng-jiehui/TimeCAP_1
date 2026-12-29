"""Matched calendar-block inference for fixed predictions. No benchmark files are opened."""
from dataclasses import dataclass
import numpy as np
from scipy.stats import binomtest
from origin7_stats import weights
from assess import metrics as confusion_metrics
from paper_common import TASKS, F1, ROC, vote
from paper_predict import PAIRS, AUX

MEASURES=('f1','kappa','ba','accuracy','auroc')
GLOBAL='equal7'
ALPHA=.05
REPS=20000
FACTORS=(1,2,4)
BOOT_SEED=2026


def bootstrap(calendar,block,reps=REPS,factor=1):
    assert tuple(calendar)==TASKS and min(block.values())>=1
    for ds,days in calendar.items():
        assert len(set(days))==len(days) and (days[1:]>days[:-1]).all()
    random=weights(calendar,block,reps,BOOT_SEED,factor)
    return {k:np.vstack([np.ones((1,len(v[0])),dtype=np.int16),v]) for k,v in random.items()}


def auc(y,score,w):
    """Weighted Mann–Whitney statistic, half credit for tied scores, NaN if one class is absent."""
    pos,neg=[np.flatnonzero(y==k) for k in (1,0)]
    if len(pos)==0 or len(neg)==0:
        return np.full(len(w),np.nan)
    neg=neg[np.argsort(score[neg],kind='stable')]
    left=np.searchsorted(score[neg],score[pos],side='left')
    right=np.searchsorted(score[neg],score[pos],side='right')
    out=np.empty(len(w))
    ties=(left!=right).any()
    for i in range(0,len(w),1024):
        chunk=w[i:i+1024]
        n=len(chunk)
        cumulative=np.zeros((n,len(neg)+1),dtype=np.int32)
        np.cumsum(chunk[:,neg],axis=1,dtype=np.int32,out=cumulative[:,1:])
        z=chunk[:,pos].astype(np.int32)
        less=cumulative[:,left]
        if ties:
            less=less+cumulative[:,right]
        denom=z.sum(1)*cumulative[:,-1]*(2 if ties else 1)
        wins=np.sum(z*less,axis=1)
        out[i:i+n]=np.divide(wins,denom,out=np.full(n,np.nan),where=denom>0)
    return out


def classification(y,act,k,w):
    """Compute confusion-based statistics only once per distinct label vector."""
    shape=act.shape[:2]
    flat=act.reshape(-1,len(y))
    unique,inverse=np.unique(flat,axis=0,return_inverse=True)
    ix=y[:,None]*k+unique.T
    indicator=np.eye(k*k,dtype=float)[ix].reshape(len(y),-1)
    scores=np.empty((len(w),len(unique),4))
    for i in range(0,len(w),512):
        cells=(w[i:i+512]@indicator).reshape(-1,len(unique),k,k)
        scores[i:i+len(cells)]=confusion_metrics(cells)
    return scores[:,inverse].reshape(len(w),*shape,4)


def draws(y,act,p,w):
    """Return [draw, method, training seed, metric], point estimate in row zero."""
    k=p.shape[-1]
    assert act.shape==p.shape[:-1] and w.shape[1]==len(y) and (w[0]==1).all()
    assert np.isin(y,np.arange(k)).all() and (w.sum(1)==len(y)).all()
    assert np.isfinite(p).all() and (p>=0).all()
    np.testing.assert_allclose(p.sum(-1),1.,atol=1.e-10)
    out=np.empty((len(w),*act.shape[:2],len(MEASURES)))
    out[...,:4]=classification(y,act,k,w)
    # Binary: positive class. Three classes: equally weighted one-versus-rest AUC.
    cache={}
    for index in np.ndindex(*act.shape[:2]):
        channel=[]
        for j in ([1] if k==2 else range(k)):
            score=p[index][:,j]
            _,ranking=np.unique(score,return_inverse=True)
            key=(j,ranking.astype('int32').tobytes())
            if key not in cache:
                cache[key]=auc(y==j,score,w)
            channel.append(cache[key])
        out[(slice(None),*index,4)]=np.mean(channel,axis=0)
    return out


def exact(a,b):
    fixed=int(np.sum(a&~b))
    hurt=int(np.sum(b&~a))
    n=fixed+hurt
    return dict(fixes=fixed,harms=hurt,mcnemar_p=float(binomtest(fixed,n).pvalue) if n else 1.)


@dataclass
class Panel:
    track: str
    task: str
    arms: tuple
    seeds: tuple
    point: np.ndarray
    estimates: np.ndarray
    correct: np.ndarray
    seed_correct: np.ndarray

    def subset(self,label,subset):
        ix=[self.arms.index(a) for a in subset]
        return Panel(label,self.task,tuple(subset),self.seeds,self.point[ix],self.estimates[:,ix],
                     self.correct[ix],self.seed_correct[ix])


def panel(name,t,d,y,raw_draws,count=None):
    count=count or len(d.seeds)
    x=raw_draws[:,:,:count]
    act=d.act[:,:count]
    voted=np.stack([vote(a,d.k) for a in act])
    return Panel(name,t,d.arms,d.seeds[:count],x[0].copy(),x.mean(2),voted==y,act==y)


def average(parts):
    """The mean statistic gives each task weight 1/7. Accuracy tests stay sample-pooled."""
    assert tuple(d.task for d in parts)==TASKS
    first=parts[0]
    assert all((a.track,a.arms,a.seeds)==(first.track,first.arms,first.seeds) for a in parts)
    return Panel(first.track,GLOBAL,first.arms,first.seeds,
        sum(a.point for a in parts)/7,sum(a.estimates for a in parts)/7,
        np.concatenate([a.correct for a in parts],1),np.concatenate([a.seed_correct for a in parts],2))


def measures(p,out):
    for i,arm in enumerate(p.arms):
        common=dict(track=p.track,dataset=p.task,arm=arm,n=p.correct.shape[1],fits=len(p.seeds))
        summary=dict(common)
        for m,key in enumerate(MEASURES):
            sample=p.point[i,:,m]
            summary[key]=sample.mean()
            summary[key+'_sd']=sample.std(ddof=1) if len(sample)>1 else ''
            np.testing.assert_allclose(p.estimates[0,i,m],sample.mean(),atol=1.e-12,equal_nan=True)
        out['metrics'].append(summary)
        for s,seed in enumerate(p.seeds):
            out['per_seed'].append(dict(common,seed=seed,**dict(zip(MEASURES,p.point[i,s]))))


def interval(v,adjust=1):
    valid=v[1:][np.isfinite(v[1:])]
    if not len(valid):
        return dict(center=float(v[0]),low=np.nan,high=np.nan,sim_low=np.nan,sim_high=np.nan,valid=0)
    a=ALPHA/2
    low,high,left,right=np.quantile(valid,[a,1-a,a/adjust,1-a/adjust])
    return dict(center=v[0],low=low,high=high,sim_low=left,sim_high=right,valid=len(valid))


def comparisons(p,out,factor):
    pairs=PAIRS+AUX+('full-archived_timecap',)
    lookup={name:j for j,name in enumerate(p.arms)}
    base=dict(track=p.track,dataset=p.task,factor=factor)
    left=[pair.split('-') for pair in pairs if all(a in lookup for a in pair.split('-'))]
    for a,b in left:
        i,j=lookup[a],lookup[b]
        test=exact(p.correct[i],p.correct[j])
        tag=a+'-'+b
        if factor==1:
            for s,seed in enumerate(p.seeds):
                out['exact_seed'].append(dict(base,comparison=tag,seed=seed,
                    **exact(p.seed_correct[i,s],p.seed_correct[j,s])))
        for m,metric in enumerate(MEASURES):
            raw=p.estimates[:,i,m]-p.estimates[:,j,m]
            family=len(PAIRS) if tag in PAIRS else len(AUX)+1
            rec=interval(raw,family)
            out['paired'].append(dict(base,comparison=tag,metric=metric,**rec,**test,
                 primary=tag in PAIRS,adjustment=family))
    if {'full','fixed_b','active','fixed'}<=set(lookup):
        both,without_a,without_b,neither=[lookup[a] for a in ('full','fixed_b','active','fixed')]
        v=p.estimates[:,both]-p.estimates[:,without_a]-p.estimates[:,without_b]+p.estimates[:,neither]
        for j,k in enumerate(MEASURES):
            out['interaction'].append(dict(base,metric=k,**interval(v[:,j])))
    for name in ('full','legacy_full','timecap','domain_roll','archived_timecap'):
        if name not in lookup:
            continue
        for metric,published in [('f1',F1),('auroc',ROC)]:
            t=p.task
            threshold=published[t] if t in published else sum(published.values())/7
            ours=p.estimates[:,lookup[name],MEASURES.index(metric)]
            bounds=interval(ours-threshold,14 if t!=GLOBAL else 2)
            out['paper'].append(dict(base,arm=name,metric=metric,published=threshold,ours=ours[0],**bounds))


def summarize(p,out,factor):
    if factor==1:
        measures(p,out)
    comparisons(p,out,factor)
