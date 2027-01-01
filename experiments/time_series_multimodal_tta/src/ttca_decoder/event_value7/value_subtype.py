"""Price a hypothesis with several mutually exclusive answers; condition on the observed answer only.

For each proposal, a multinomial response model supplies P(answer|background).
The signed offsets are learned from earlier settled predictions. A scalar normalizer makes
the pre-search probability exactly the expectation over answers. If the answer is absent,
or the current view is masked, no update occurs.
"""
from value_swap import (OUT,ROOT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,informative,legacy,moved,reach,BOUND,
       absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,STATION,ARTICLE,VIEW,MIN,
       periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,re,EXPLORE,ALL,FORMS,
       TYPES,DEPLOY,CLIP,RIDGE,EPS,posterior_,fast,prior_value,quality,tickets,columns,base,marker as costed,
       load,mixed,pre,response_,additional,CALENDAR)
import value_swap
from value_atlas import (HOUSE,BOOK,POWER,LANG,DEPTH,HARMONIC,ISSUE,PRESS,bank,STAMP,softmax,rankdata,ndtri,
               sha256,expit,logit,brier,metrics)
import value_atlas
from value_assimilate import normal,residual as orthogonal
import value_assimilate

from value_witnesses import (OPTIONS,FIRST,REG,SMALL,GAP,SHARE,estimate,pairwise,class_covariance,mark as quotes,
        shared,witnesses,entries,trends)
import value_witnesses
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from itertools import permutations,combinations

from value_facets import (ROOM,NOTE,POINT,AERO,TAPE,PAPER,DATES,POINTS,NAMES,SPAN,HALF,LENS,EXTRA,TRACE,SAMPLE,
        LIMITED,MONEY,AGE,collection)
import value_facets
from value_antecedent import prepare
from value_assembly import fit as joint

from value_sense import (AREA,QUERIES,RECIPE,TRIALS,SLOTS,EXAMPLES,MIN_EVENTS,MAX_TERMS,FIRST,
          choices,statistics_,norm,identifier,selected,parse)
from value_antecedent import project as regress
import value_sense

from value_qualifier import (PANEL,INDEX,TYPED,AUTOMATIC,COMPETITORS,SPLIT,FACETS,CODES,BASE,
     SCALE,GOAL,listed,receipts,assignment,regress)
import value_qualifier

LEDGER=PANEL/'prices'
CELLS=len(CODES)
SMOOTH=1.
RISK=1.
TOLERANCE=1.e-8
PRICE_SEED=2026
SCENES=('fit','cal','review')
METHODS=('calibrated','literal','unrestricted')
METHOD=METHODS[0]
BASIS='calendar'
CHOSEN=tuple((v,BASE)for v in FACETS)+tuple((v,g)for v in (TYPED,AUTOMATIC)for g in SPLIT[1:])


def adjust(u,m):
    u=np.maximum(u,0.)
    s=u.sum(-1,keepdims=True)
    return np.divide(u,s,out=np.broadcast_to(m,u.shape).copy(),where=s>0.)


def measure(h,z,x,c):
    n,w=x.shape
    obs=x>=0
    truth=np.eye(h['p'].shape[-1])[h['y']][:,c]
    p=h['p'][:,c]
    q=np.eye(CELLS)[x.clip(0)]*obs[:,:,None]
    a=regress(h['context'],q.reshape(n,-1),np.repeat(obs,CELLS,1))
    joint=np.vstack((h['context'],controls(z)))@a.T
    totals=obs.sum(0)
    marginal=q.sum(0)/totals.clip(min=1)[:,None]
    default=marginal.copy();default[totals==0,0]=1.
    corr=adjust(joint.reshape(-1,w,CELLS),default[None])
    mu=(corr*totals[None,:,None]+SMOOTH*default[None])/(totals[None,:,None]+SMOOTH)
    # The contrast is residualized against what the common forecast state predicted the search would yield.
    x0=(q-mu[:n])*obs[:,:,None]
    y=truth-p
    v=p*(1.-p)
    force=(x0*y[:,:,None]).sum(0)
    H=(x0.transpose(1,2,0)@(x0*v[:,:,None]).transpose(1,0,2))
    beta=np.linalg.solve(H+RISK*np.eye(CELLS),force[:,:,None])[:,:,0]
    qsum=q.sum(0);beta=np.where(qsum>0.,beta,0.)
    assert np.max(abs(mu.sum(-1)-1.))<1.e-8
    return dict(mu=mu[n:],beta=beta,count=qsum,score=force,truth=(q*truth[:,:,None]).sum(0),
          expected=(q*p[:,:,None]).sum(0),n=totals)


def allowed(beta,mode):
    theta=beta.copy()
    if mode=='literal':
        # Keep co-occurrence separate. Only the direction relative to the neutral entry is constrained.
        theta-=theta[:,:1].copy()
        theta[:,1:3]=theta[:,1:3].clip(min=0.)
        theta[:,3:5]=theta[:,3:5].clip(max=0.)
        theta[:,5]=0.
    elif mode not in METHODS:raise KeyError(mode)
    span=np.ptp(theta,axis=-1,keepdims=True)
    return theta/np.maximum(1.,span/BOUND)


def multiplier(p,x):
    # For p=0 or p=1 the visible distribution remains degenerate.
    e=np.exp(x)
    return (e-1.)/(1.+p*(e-1.))


def couple(p,mu,theta):
    # Solve sum mu * (q-p)/(p*(1-p))=0. No divide-by-zero at extreme probabilities.
    # p [...], mu broadcastable to [..., cells], theta [proposal, cells].
    p=p[...,None];origin=np.zeros_like(p)+np.sum(mu*theta,-1,keepdims=True)
    for _ in range(6):
        slope=multiplier(p,theta-origin)
        err=np.sum(mu*slope,-1,keepdims=True)
        denom=np.sum(mu*(1.+(1.-p)*slope)*(1.-p*slope),-1,keepdims=True)
        origin+=err/denom.clip(min=1.e-9)
    inc=theta-origin
    assert np.min(inc)>=-BOUND-1.e-7 and np.max(inc)<=BOUND+1.e-7
    assert np.max(abs(np.sum(mu*multiplier(p,inc),-1)))<TOLERANCE
    return inc


def payout(z,c,mu,change):
    k=z['p'].shape[-1]
    p=z['p'][:,:,None,None,:]
    w=1.+np.eye(k)[c][:,None,:]*np.expm1(change[...,None])
    p1=p*w
    p1/=p1.sum(-1,keepdims=True)
    initial=np.max(z['off']+z['slope']*z['p'],-1)
    final=np.max(z['off'][:,:,None,None]+z['slope'][:,:,None,None]*p1,-1)
    bonus=np.sum(final*mu[None],axis=-1)-initial[:,:,None]
    assert np.min(bonus)>-1.e-8
    return np.maximum(0.,bonus.mean(0))


def plan(z,c,params,mode=METHOD):
    theta=allowed(params['beta'],mode)
    mu=params['mu']
    p=z['p'][:,:,c]
    delta=couple(p,mu,theta)if mode!='unrestricted'else np.broadcast_to(theta.clip(-BOUND,BOUND),(*p.shape,CELLS))
    price=payout(z,c,mu,delta)if mode!='unrestricted'else np.ones_like(mu[:,:,0])
    return price,delta


def extract(replies,changes):
    q=replies[None,:,:,None].clip(0)
    sel=np.take_along_axis(changes,q,axis=-1)[...,0]
    return np.where((replies>=0)&(abs(sel)>TOLERANCE),sel,0.)


def mark(s):return LEDGER/s/'complete.json'


def cfg(s):
    return dict(code=sha(Path(__file__)),data=sha(INDEX),stage=s,backend=sha(Path(value_qualifier.__file__)),
         seed=SEED,seeds=list(SEEDS),exposure=SMOOTH,ridge=RISK,bound=BOUND,variants=[list(r)for r in CHOSEN],
         from_forecasts=sha(quotes(s)),eligible=sorted(informative()),models=list(METHODS))


def train(t,s):
    h,z=history(t,s);old=previous_indices(h,z);u=listed(t)[0]
    c=np.array([r['claim']for r in u])
    out=dict(ix=z['ix'],ids=z['ids'],old=old,c=c)
    assert np.all(data(t)['times'][old]<z['times'])
    if t not in informative():return out
    values=[]
    for v,m in CHOSEN:
        x=receipts(t,v,m)[h['ix']]
        values.append(measure(h,z,x,c))
    for name in values[0]:out[name]=np.stack([r[name]for r in values])
    return out


def run(s):
    f=mark(s);tic=monotonic();params=cfg(s)
    if f.exists():
        for t in TASKS:load_(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        note=f.parent/(t+'.json');p=note.with_suffix('.npz')
        if not note.exists():
            a=monotonic();pack=train(t,s)
            if not p.exists():save_npz(p,**pack)
            else:
                with np.load(p,allow_pickle=False)as prev:
                    for k,v in pack.items():np.testing.assert_equal(prev[k],v)
            publish(note,dict(cfg=params,hash=sha(p),utc=utc(),seconds=monotonic()-a))
        h=read(note);assert h['cfg']==params and sha(p)==h['hash']
        files[t]=sha(note)
        print(s,t,round(monotonic()-tic,1))
    publish(f,dict(cfg=params,files=files,utc=utc(),seconds=monotonic()-tic))


@lru_cache(21)
def load_(t,s):
    f=mark(s);note=f.parent/(t+'.json');p=note.with_suffix('.npz');r=read(note);m=read(f)
    assert m['cfg']==r['cfg']==cfg(s)and m['files'][t]==sha(note)and r['hash']==sha(p)
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    np.testing.assert_array_equal(d['ids'],state(t,s)['ids'])
    return d


@lru_cache(480)
def opportunity(t,s,v,g,rule,prior_name=BASIS):
    info=load_(t,s)
    idx=CHOSEN.index((v,g))
    args={k:info[k][idx]for k in ('mu','beta')}
    return plan(base(t,s,prior_name),info['c'],args,rule)


def issued(t,s,v,g,when='now'):
    r=load_(t,s)
    return receipts(t,v,g)[r['old'if when=='past'else'ix']]


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',nargs='+',choices=SCENES)
    for s in p.parse_args().stages:run(s)
