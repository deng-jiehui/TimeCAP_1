"""Reconstruct decision changes a signed search result can cause, on old, settled predictions only.

Simultaneous matched rank units. Estimate a source's direction on the first history, then account for how
often ranking the same outcomes on the second history helps an actual false positive or false negative.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_partition import (FOLDER,DESCRIPTOR,MEASURE,AXES,SMOOTH,EPS,CAP,MEAN,
             MARGINAL,MINIMUM,matrix,partitions,proportions,move,load,mark as indexed,signal,inventory)
from value_assimilate import limit
from value_repoll import INCUMBENTS,benchmark
from value_check import brier
from scipy.special import expit,logit,softmax,ndtr
from value_backcast import delivery,moved
import value_partition,value_repoll

HOME=FOLDER/'crossing'
EARLIER='fit'
SECOND='cal'
HOLDOUT='review'
WEIGHT=6.
DIAGONAL=.025
SUPPORT=24
RANK='rank'
GAP='gap'
WEAK='raw'
WAVE='innovation'
TYPES=(RANK,GAP,WEAK,WAVE)
CLIP=1.5
BATCH=320
FLOOR=1.e-8


def class_ranks(x,available,reference,min_points=SUPPORT):
    """Calculate both past and present midranks solely in the earlier distribution."""
    rank=np.zeros_like(x)
    for j in range(x.shape[1]):
        subset=x[:reference,j][available[:reference,j]]
        if len(subset)<min_points or np.ptp(subset)<FLOOR:continue
        ordered=np.sort(subset);val=x[available[:,j],j]
        a=ordered.searchsorted(val,'left');b=ordered.searchsorted(val,'right')
        rank[available[:,j],j]=(a+b+1.)/(2.*(len(ordered)+1.))-.5
    return rank


def leverage(p,axis):
    share,total=proportions(p)
    return share[:,axis],total[:,axis]


def orientation(x,ok,y,a,k):
    """Direction by training-only pair ordering. Marginal orientation cannot use the new labels or a late value."""
    g=matrix(k)[a]
    left=g[0,y];right=g[1,y]
    support=ok.T@np.column_stack((left,right))
    means=(x.T@np.column_stack((left,right)))/(support+WEIGHT)
    side=means[:,0]-means[:,1]
    return np.sign(side)*np.minimum(1.,abs(side)*np.sqrt(support.min(1)))


def propensity(p,a,m):
    share,raw=leverage(p,a)
    base=class_ranks(share[:,None],np.ones((len(share),1),bool),m).ravel()
    return base,share,raw


def deviation(q,x,v,m,method):
    observed=np.where(v,x,0.)
    diff=observed-q[:,None]
    if method==GAP:result=diff
    elif method==RANK:result=observed
    elif method==WAVE:
        h=q[:,None]
        xx=(v[:m]*h[:m]**2).sum(0)
        xy=(observed[:m]*h[:m]).sum(0)
        result=observed-h*(xy/(xx+DIAGONAL))
    elif method==WEAK:result=x
    else:raise KeyError(method)
    return np.where(v,result,0.)


def fit_(h,z,x,ok,axis,method):
    p=np.vstack((h['p'],z['p'].mean(0)));m=len(h['ix']);k=p.shape[-1]
    u,_,_=propensity(p,axis,m);r=np.where(ok,ndtr(x)-.5,0.)
    action=orientation(r[:m],ok[:m],h['y'],axis,k)
    flag=(ok[:m].sum(0)>=SUPPORT)
    signal_,hess,_=signal(p[:m],h['y'])
    change=deviation(u,r*np.sign(action),ok,m,method)
    if method==WEAK:change=np.where(ok,x*np.sign(action),0.)
    first=change[:m]
    strength=first.T@signal_[:,axis]
    amount=(first**2).T@hess[:,axis]
    positive=np.maximum(0.,strength)/(amount+WEIGHT)
    effect=np.clip(np.where(flag,positive*abs(action),0.)*change[m:],-CLIP,CLIP)
    return effect,action,strength/np.sqrt(amount+WEIGHT)


def next_change(p,amount,a):
    return move(p[:,None,:],a,amount)


def receipts(t,s):
    meta,d=load(t,s);h,z=history(t,s)
    assert np.array_equal(h['ix'],d['at'])and np.array_equal(d['ix'],z['ix'])
    return h,z,meta,d


def value_of_move(z,y,step,axis):
    """One exposure per target. Track saved and lost decisions separately from the proper-score criterion."""
    n=len(y);m=step.shape[1];k=z['p'].shape[-1]
    delta=np.zeros((n,m));fixed=np.zeros_like(delta);hurt=np.zeros_like(delta)
    loss=np.zeros_like(delta)
    for off,slope,prob,pred in zip(z['off'],z['slope'],z['p'],z['pred']):
        p1=next_change(prob,step,axis)
        j=(off[:,None,:]+slope[:,None,:]*p1).argmax(-1)
        old=pred==y;new=j==y[:,None]
        loss+=.5*(np.square(prob-np.eye(k)[y]).sum(-1)[:,None]-np.square(p1-np.eye(k)[y,None,:]).sum(-1))
        fixed+=new&~old[:,None];hurt+=~new&old[:,None]
        delta+=np.abs(p1-prob[:,None,:]).sum(-1)/2.
    return {a:b/len(SEEDS)for a,b in dict(cost=delta,correct=fixed,harm=hurt,gain=loss).items()}


def normalize(stats):
    m={}
    for name,x in stats.items():
        m[name]=x.sum(0)
        m[name+'_sd']=np.sqrt(np.square(x).sum(0))
    return m


def moves(h,z,d,a,method,alternative=False):
    m=len(h['ix'])
    x=d['raw'];ok=d['visible']
    if alternative:
        x=np.vstack((x[:m],d['previous_raw']))
        ok=np.vstack((ok[:m],ok[m:]&d['was']))
    return fit_(h,z,x,ok,a,method)


def assess(t):
    h,z,meta,d=receipts(t,EARLIER)
    assert z['end'].max()<limit(t,SECOND)
    y=training(t)[z['ix']]
    arrays={}
    for method in TYPES:
        scores=defaultdict(list)
        for axis in range(len(matrix(z['p'].shape[-1]))):
            step,orientation_,score=moves(h,z,d,axis,method)
            prior,_,_=moves(h,z,d,axis,method,True)
            bucket=defaultdict(list)
            for lo in range(0,len(meta),BATCH):
                sl=slice(lo,lo+BATCH)
                active=step[:,sl]
                values=value_of_move(z,y,active,axis)
                stale=value_of_move(z,y,prior[:,sl],axis)
                for k,v in normalize(values).items():bucket[k].append(v)
                bucket['prior'].append(stale['gain'].sum(0))
                for sign,type_ in ((1,'for'),(-1,'against')):
                    for k,v in values.items():bucket[k+'_'+type_].append(np.where(sign*active>0,v,0.).sum(0))
            for k,v in bucket.items():scores[k].append(np.concatenate(v))
            scores['strength'].append(score);scores['earlier'].append(orientation_)
            scores['amount'].append(np.percentile(np.abs(step),90,axis=0))
        arrays.update({method+'_'+k:np.stack(v,1)for k,v in scores.items()})
    return dict(ids=z['ids'],**arrays)


def application(t,s):
    h,z,meta,d=receipts(t,s);out={}
    for method in TYPES:
        now=[];stale=[];fitted=[]
        for axis in range(len(matrix(z['p'].shape[-1]))):
            step,axis_,score=moves(h,z,d,axis,method)
            old,_,_=moves(h,z,d,axis,method,True)
            now.append(step);stale.append(old);fitted.append(axis_)
        out.update({method+'_fresh':np.stack(now,2),method+'_older':np.stack(stale,2),
                    method+'_orientation':np.stack(fitted,1)})
    return dict(ids=z['ids'],visible=d['visible'][len(h['ix']):],**out)


def seal(s):return HOME/s/'complete.json'


def cfg(s):
    return dict(stage=s,code=sha(Path(__file__)),source=sha(indexed(s)),parent=sha(indexed(EARLIER)),
                incumbent=sha(STAMP),fit=EARLIER,training_end={t:int(limit(t,SECOND))for t in TASKS},
                scale=WEIGHT,diagonal=DIAGONAL,support=SUPPORT,limit=CLIP,versions=list(TYPES),
                seeds=list(SEEDS),seed=SEED,components=[sha(Path(m.__file__))for m in
                 (value_assimilate,value_partition)])


def run(s):
    start=monotonic();f=seal(s);params=cfg(s)
    if f.exists():
        for t in informative():open_(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in sorted(informative()):
        file=f.parent/(t+'.json');path=file.with_suffix('.npz')
        if not file.exists():
            x=assess(t)if s==EARLIER else application(t,s)
            if path.exists():
                with np.load(path,allow_pickle=False)as a:
                    for k,v in x.items():np.testing.assert_equal(v,a[k])
            else:save_npz(path,**x)
            publish(file,dict(config=params,file=sha(path),utc=utc()))
        m=read(file);assert m['config']==params and m['file']==sha(path)
        files[t]=sha(file)
        print(utc(),s,t,round(monotonic()-start,2))
    publish(f,dict(config=params,files=files,seconds=monotonic()-start,utc=utc()))


@lru_cache(12)
def open_(t,s):
    f=seal(s);file=f.parent/(t+'.json');m=read(f);p=file.with_suffix('.npz')
    note=read(file)
    assert cfg(s)==m['config']==note['config']and m['files'][t]==sha(file)and sha(p)==note['file']
    with np.load(p,allow_pickle=False)as a:x=dict(a)
    np.testing.assert_equal(state(t,s)['ids'],x['ids'])
    return x


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',choices=(EARLIER,SECOND,HOLDOUT),nargs='+')
    for s in p.parse_args().stages:run(s)
