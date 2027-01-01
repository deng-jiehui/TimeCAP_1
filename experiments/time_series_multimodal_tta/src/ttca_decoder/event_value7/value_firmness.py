"""What fraction of errors cannot possibly be repaired by the deployed bounded reader? No outcome oracle."""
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

WORK=OUT/'open_evidence'/'confidence'
NOTE=WORK/'pressure_polytope.json'
PRIMARY='strict'
INCUMBENT='agent'
PRIOR='routine'
LIMITS=(MAXIMUM,2*MAXIMUM)
EXPOSURE=(.5,.8,.95)
TOL=1.e-10


def box(z,cap):
    """Feasibility under the entire rectangular logit bound. Count ties as possible repairs.

    Set the candidate's mass to its maximum; doing so only helps its score. With total mass S,
    every competing class must lie above its floor and below BOTH its mass cap and the
    linear upper bound implied by its affine decision score. Their required mass S - B_j must
    not exceed the sum of these minima. Enumerate all linear pieces for small class counts.
    """
    m=z['p'].shape[-1];v=z['off'];u=z['slope']
    assert 0<m<=8 and cap>=0. and np.all(u>=0.)
    p=softmax(logits(z['p']),axis=-1)
    a=p*np.exp(-cap);b=p*np.exp(cap)
    possible=np.zeros_like(p,dtype=bool)
    for j in range(m):
        others=[q for q in range(m)if q!=j]
        lo=b[...,j]+a[...,others].sum(-1);hi=b.sum(-1)
        good=np.ones_like(lo,bool)
        def restrict(x,y):
            # x*S <= y with a numerical slack. Relaxing ties gives a lower bound on irreparable errors.
            y=y+TOL
            cut=np.divide(y,x,out=np.zeros_like(lo),where=np.abs(x)>1.e-14)
            np.minimum(hi,cut,out=hi,where=x>1.e-14)
            np.maximum(lo,cut,out=lo,where=x< -1.e-14)
            good[(np.abs(x)<=1.e-14)&(y<0.)]=False
        c=u[...,j]*b[...,j]
        for k in others:restrict(v[...,k]-v[...,j],c-u[...,k]*a[...,k])
        for chosen in product((False,True),repeat=len(others)):
            slope=np.ones_like(lo);intercept=b[...,j].copy()
            for take,k in zip(chosen,others,strict=True):
                if take:
                    w=u[...,k]
                    slope+=np.divide(v[...,k]-v[...,j],w,out=np.zeros_like(lo),where=w>0)
                    intercept+=np.where(w>0,c/np.where(w>0,w,1.),b[...,k])
                else:intercept+=b[...,k]
            restrict(slope,intercept)
        possible[...,j]=good&(hi>=lo-TOL)
    # An unchanged prediction is always a valid action, even under logit flooring.
    return possible|np.eye(m,dtype=bool)[z['pred']]


def origin(t,s,level):
    z=state(t,s)
    if level==PRIOR:return z
    if level==PRIMARY:return benchmark(t,s,PRIMARY)
    if level==INCUMBENT:
        a=pick(result(OLDER,t,s),'strict_agent')
        return z|dict(p=a['p'],pred=a['pred'])
    raise KeyError(level)


def counts(z,y):
    ns,n,m=z['p'].shape
    p=z['p'].mean(0)
    w=vote(z['pred'],m)
    a=z['pred']!=y[None];partial=z['p'].max(-1)
    wrong=w!=y
    out=dict(n=n,errors=int(wrong.sum()),distinct_errors=int(a.any(0).sum()),seed_errors=int(a.sum()))
    for cap in LIMITS:
        k='x'+str(round(np.exp(cap)))
        feasible=box(z,cap)
        yes=np.take_along_axis(feasible,y[None,:,None],axis=-1)[:,:,0]
        out[k+'_impossible']=int(np.sum((~yes)&a))
        out[k+'_unreachable_all']=int(np.sum((~yes).all(0)))
        out[k+'_fixed_all']=int(np.sum((feasible.sum(2)==1).all(0)))
        out[k+'_mobile']=int(np.sum((feasible.sum(2)>1).any(0)))
    for bound in EXPOSURE:
        b=int(100*bound)
        rows=partial>=bound
        out['count_'+str(b)]=int(rows.sum())
        out['errors_'+str(b)]=int((a&rows).sum())
        out['implied_'+str(b)]=float((1.-partial[rows]).sum())
        out['argmax_errors_'+str(b)]=int((rows&(z['p'].argmax(-1)!=y[None])).sum())
    return out


def settings():
    return dict(code=sha(Path(__file__)),source=sha(SETUP),log=sha(payoff()),cutoffs=list(EXPOSURE),
        limit=LIMITS[0],controls=[sha(snapshot(k,CLOSE))for k in (AUTOMATIC,OLDER)],
        routines=[sha(records(k))for k in (TRAIN,CLOSE)],seeds=list(SEEDS),seed=SEED)


def run():
    tic=monotonic();f=NOTE;q=f.with_suffix('.csv')
    cfg=settings()
    if f.is_file():
        assert read(f)['spec']==cfg and sha(q)==read(f)['table']
        return
    rows=[]
    for s,v in [(TRAIN,PRIOR),(CLOSE,PRIOR),(CLOSE,PRIMARY),(CLOSE,INCUMBENT)]:
        acc=Counter()
        for t in TASKS:
            if t not in informative():continue
            z=origin(t,s,v)
            y=training(t)[z['ix']]
            a=counts(z,y);acc.update(a)
            rows.append(dict(task=t,stage=s,version=v,**a))
        rows.append(dict(task='eligible',stage=s,version=v,**acc))
        print(s,v,*[k+'='+str(acc[k])for k in ('n','seed_errors','x2_impossible','x4_impossible','x2_mobile')])
    publish(f,dict(spec=cfg,table=table(q,rows),seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':ArgumentParser().parse_args();run()
