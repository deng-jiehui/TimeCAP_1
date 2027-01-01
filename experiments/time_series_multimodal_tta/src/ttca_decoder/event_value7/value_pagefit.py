"""Estimate one conditional evidence update per issue or report, keeping the forecaster shared and frozen."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_last import receipt as records
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_partition import (load as terms,mark as inventory,inventory as sources,brief)
from value_purchasestudy import TRIAL as OLDER
from value_stipulate import TRIAL as AUTOMATIC
from value_skills import logits
from scipy.special import softmax
from itertools import product,chain
import value_assimilate,value_trials,value_last,value_partition,value_repoll,value_backcast
from value_firmness import WORK,PRIMARY,INCUMBENT,PRIOR,origin,box,NOTE
from value_topicviews import load as returns,mark as searched,CROWD,DESK,DIGITS,PLAIN,HEADER_ONLY
from value_actionloss import measure,partitions,apply as as_is
from value_purchases import (weights,value,plans,act,schedule,post_value,RAW,WRITTEN,BETTER,
     DYNAMIC,POST,FREE,AUTO,SEPARATE,COLD,SHUFFLED,ENOUGH,paired)
from value_purchasestudy import (proposals_,check_controls,FEE,ROLE)
from scipy.optimize import brentq
import value_actionloss,value_topicviews,value_purchases,value_purchasestudy,value_firmness
from value_units import temperature,calibrated
from value_atlas import BOOK
from value_sensors import INVENTORY
from value_speechbank import SIGN
from scipy.optimize import minimize
from scipy.special import logsumexp
import value_units,value_sensors,value_atlas,value_speechbank

HOME=WORK/'pages'
MODEL=HOME/'readings'
HORIZONS=(TRAIN,*PHASES)
BATCH=32
RIDGE=8.
CLIP=2.
TOL=1.e-10
MAXITER=120
TRACK=('observed','usable','change','previous','stamp','id','support','age','count','width','scale')


def separate(train,targets,finish,cut):
    # The reader applied after training stays fixed through calibration and historical review.
    ids=np.asarray(train,int)
    assert np.all(finish[ids]<cut[targets].min())and not set(ids).intersection(targets)


def rolling(t,s):
    d=data(t);z=state(t,s)
    history_,_=history(t,TRAIN)
    h=state(t,TRAIN);horizon=state(t,CLOSE)['times'].min()
    days=np.r_[history_['ix'],h['ix'][h['end']<horizon]]
    assert len(set(days))==len(days)and np.all(np.diff(days)>0)
    if s==TRAIN:
        for j in range(0,len(z['ix']),BATCH):
            row=np.arange(j,min(j+BATCH,len(z['ix'])))
            ids=days[d['end'][days]<z['times'][j]]
            separate(ids,z['ix'][row],d['end'],d['times'])
            yield ids,row
        return
    assert s in PHASES
    separate(days,z['ix'],d['end'],d['times'])
    yield days,np.arange(len(z['ix']))


def gain(x,y,offset,lambda_=RIDGE):
    k=offset.shape[1];m=x.shape[1]
    if m==0 or not np.any(x):return np.zeros((m,k))
    labels=np.eye(k)[y]
    def loss(v):
        coef=v.reshape(m,k);a=offset+x@coef
        z=logsumexp(a,axis=1,keepdims=True)
        q=np.exp(a-z)
        return float(z.sum()-(labels*a).sum()+.5*lambda_*(v@v)),(x.T@(q-labels)).ravel()+lambda_*v
    solution=minimize(loss,np.zeros(k*m),method='L-BFGS-B',jac=True,
              options=dict(ftol=1.e-12,gtol=1.e-6,maxiter=MAXITER,maxls=65))
    # Strong convexity bounds Euclidean parameter error by ||gradient|| / ridge,
    # including when the line search can no longer resolve an improvement.
    uncertainty=float(np.linalg.norm(loss(solution.x)[1])/lambda_)
    if not np.isfinite(uncertainty)or uncertainty>1.e-4:
        raise RuntimeError(str((solution.message,uncertainty,m,k,float(np.max(abs(x))))))
    a=solution.x.reshape(m,k)
    assert np.all(np.isfinite(a))and np.max(np.abs(a.sum(-1)))<1.e-4
    return a


def limit(up):
    return up/np.maximum(1.,np.abs(up).max(-1,keepdims=True)/CLIP)


def old_state(t):
    h,z=history(t,TRAIN)
    n=len(data(t)['ids']);m=h['context'].shape[1]
    p=np.full((n,h['p'].shape[1]),np.nan)
    c=np.full((n,m),np.nan)
    p[h['ix']]=h['p'];p[z['ix']]=z['p'].mean(0)
    c[h['ix']]=h['context'];c[z['ix']]=controls(z)
    return p,c


def before(t,z):
    a=data(t)['times']
    assert (np.diff(a)>=0).all()
    j=np.searchsorted(a,z['times'],'left')-1
    assert (j>=0).all()and (a[j]<z['times']).all()
    return j


def block(t,z,ids,row,meta,raw,p,c,y,old):
    d=data(t)
    # Normalize an older release at today's prior and calendar, holding the model and gates fixed.
    new=z['ix'][row];r=old[row]
    xi=np.r_[ids,new,r]
    a=raw['x'][xi];n=len(ids);size=len(row)
    u,v=normal(a[:n],a[n:])
    ctrl=controls(z)[row]
    x=residual(c[ids],np.vstack([ctrl,ctrl]),u,v)
    assert np.isfinite(x).all()and np.all(x[~v]==0.)
    h=p[ids];labels=y[ids]
    beta=temperature(h,labels)
    q=logits(h)*beta
    k=q.shape[1];groups=len(meta)
    changes=np.zeros((2*size,groups,k))
    full=v[n:]
    seen=np.zeros((size,groups),bool);usable=seen.copy()
    count=np.zeros((size,groups),int)
    details=[];offset=0
    for j,item in enumerate(meta):
        width=len(item['terms']);g=slice(offset,offset+width)
        assert np.all(raw['group'][g]==j)
        offset+=width
        valid=np.any(v[:n,g],axis=0)
        count[:,j]=np.isfinite(a[n:n+size,g]).sum(1)
        seen[:,j]=count[:,j]>0
        usable[:,j]=full[:size,g].any(1)
        xx=x[:,g][:,valid]
        present=v[:n,g].any(1)
        if xx.shape[1]:
            norm=np.sqrt(np.sum(xx[:n]**2)/max(present.sum(),1))
            factor=max(1.,float(norm))
        else:factor=1.
        coef=gain(xx[:n]/factor,labels,q)
        changes[:,j]=limit(xx[n:]@(coef/factor))
        details.append(dict(j=j,n=int(present.sum()),width=int(valid.sum()),scale=factor,
                    coef=coef/factor,selected=np.flatnonzero(valid)))
    assert offset==x.shape[1]and not np.any(usable&~seen)
    assert np.all(changes[:size][~usable]==0.)
    stamp=raw['at'][new]
    assert np.all(stamp[seen]>0)and np.all(stamp<d['times'][new,None])
    refs=raw['receipt'][new]
    assert not np.any((refs=='')&seen)
    age=d['times'][new,None]-stamp
    assert np.all(age>0)
    td=dict(stamp=stamp,id=refs,observed=seen,usable=usable,change=changes[:size],
            previous=changes[size:],count=count,age=age,scale=np.full(size,beta),
            width=np.array([a['width']for a in details])[None].repeat(size,0),
            support=np.array([a['n']for a in details])[None].repeat(size,0))
    return td,details


def spec(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stage=s,
        origin=sha(SETUP),new=sha(records(s)),old=sha(records(TRAIN)),release=sha(STAMP),
        source=[sha(f)for f in (BOOK,INVENTORY,SIGN)],
        helpers=[sha(Path(m.__file__))for m in
              (value_units,value_partition,value_assimilate,value_atlas,value_sensors,value_speechbank)],
        limits=[BATCH,CLIP,RIDGE,MAXITER],last='before_cal')


def mark(s):return MODEL/s/'complete.json'


def compute(t,s):
    z=state(t,s);pack=[];last=[]
    meta,raw=sources(t)
    n=len(z['ids']);d=data(t)
    np.testing.assert_array_equal(raw['ids'],d['ids'])
    result_=dict(ids=z['ids'],ix=z['ix'],clock=z['times'])
    if t not in informative():
        for k in TRACK:result_[k]=np.empty((n,0))
        return result_,[],[]
    p,c=old_state(t);old=before(t,z);y=training(t)
    steps=[]
    for ids,row in rolling(t,s):
        assert max(ids)<len(y)
        fields,last=block(t,z,ids,row,meta,raw,p,c,y,old)
        pack.append(fields)
        steps.append(dict(n=len(ids),until=int(d['end'][ids].max()),cut=int(z['times'][row[0]]),
                     beta=float(fields['scale'][0]),first=int(row[0]),size=len(row)))
    for k in TRACK:result_[k]=np.concatenate([p_[k]for p_ in pack])
    if s!=TRAIN:
        # Export a fixed, old-support linear reader for the signed query writer and audit.
        k=z['p'].shape[-1]
        w=np.zeros((raw['x'].shape[1],k))
        for row in last:
            loc=np.flatnonzero(raw['group']==row['j'])
            w[loc[row['selected']]]=row['coef']
        result_['fixed']=w
    return result_,steps,meta


def run(stages):
    for s in stages:
        tic=monotonic();f=mark(s);cfg=spec(s)
        if f.is_file():
            assert read(f)['spec']==cfg
            continue
        assert not (OUT/'frozen.json').exists()
        files={}
        for t in TASKS:
            q=f.parent/(t+'.npz');note=q.with_suffix('.json')
            if not note.is_file():
                now=monotonic();d,steps,meta=compute(t,s)
                if not q.exists():save_npz(q,**d)
                else:
                    with np.load(q,allow_pickle=False)as prev:
                        for k,v in d.items():np.testing.assert_array_equal(prev[k],v)
                publish(note,dict(spec=cfg,sha=sha(q),steps=steps,menu=digest(meta),actions=len(meta),
                                 seconds=monotonic()-now,utc=utc()))
            r=read(note)
            assert sha(q)==r['sha']and r['spec']==cfg
            files[t]=sha(note)
            print(utc(),s,t,r['actions'],len(r['steps']),round(monotonic()-tic,1))
        publish(f,dict(spec=cfg,files=files,utc=utc(),seconds=monotonic()-tic))


@lru_cache(21)
def reading(t,s):
    f=mark(s);q=f.parent/(t+'.npz');note=q.with_suffix('.json')
    info=read(f);doc=read(note)
    assert info['spec']==doc['spec']==spec(s)and info['files'][t]==sha(note)and sha(q)==doc['sha']
    with np.load(q,allow_pickle=False)as fp:d=dict(fp)
    np.testing.assert_array_equal(d['ids'],state(t,s)['ids'])
    entries=sources(t)[0]if t in informative()else []
    assert doc['menu']==digest(entries)
    if entries:
        assert np.all(d['stamp']<d['clock'][:,None])
        if s=='review':np.testing.assert_allclose(d['fixed'],reading(t,CLOSE)[1]['fixed'],rtol=1.e-7,atol=1.e-8)
    return entries,d


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',choices=HORIZONS,nargs='+')
    run(p.parse_args().stages)
