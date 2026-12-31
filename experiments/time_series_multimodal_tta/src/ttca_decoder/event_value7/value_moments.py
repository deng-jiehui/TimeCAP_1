"""Learn whether to ask and whether to revise by pricing both actions against exact retention."""
from value_data import (np,SEED,SEEDS,TASKS,DAY,OUT,read,sha,Path,digest,publish,training,SETUP,
                        positions,data,limits,utc,lru_cache,monotonic,ArgumentParser,Counter)
from value_panel import batch,marker,modify,posterior,PROMPTS,TEXT,TITLE,TOPICS
from value_check import brier
from sklearn.ensemble import ExtraTreesRegressor
from dataclasses import dataclass
import re

# The pre-action object excludes article ids, returned scores, hit status, headings and body features.
BEFORE=('queries','wording','times','start','end','p','off','slope','pred')
WAIT=0
MAX_DELTA=.5
HISTORIES=('fit','cal','review')
SOURCE=OUT/'policies/moments'
TREES=64
LEAF=40
PLAN=dict(leaf=LEAF,trees=TREES,seeds=list(SEEDS),pre_features=list(BEFORE),upper=MAX_DELTA,step=.25,
    objective='Brier(original) minus Brier(action), exact quadratic; skip and retain have zero value',
    before='compare expected value of one search with no search; no current hit features',
    after='bound empirical correction at the shared prior; use a common reader for every query')
TOKEN=re.compile(r'[a-z0-9]+',re.I)


def wordsets(strings):
    return [set(TOKEN.findall(x.lower()))for x in strings]


def angle(a,b):
    return (a*b).sum(-1)


def temporal(z):
    p=z['p'].mean(0)
    votes=z['pred']
    q=np.sort(p,axis=1)
    score=np.sort((z['off']+z['p']*z['slope']).mean(0),axis=1)
    return np.column_stack((q[:,-1],q[:,-2],q[:,-1]-q[:,-2],q[:,0],p[:,0],p[:,-1],
        -(p*np.log(p+1.e-12)).sum(1),z['p'].std(0).mean(-1),score[:,-1]-score[:,-2],
        (votes!=votes[:1]).any(0),(votes!=p.argmax(-1)).mean(0),votes.mean(0),
        (z['end']-z['start'])/DAY,(z['start']-z['times'])/DAY,np.full(len(p),p.shape[1])))


def pre_action(state):
    assert set(state)==set(BEFORE)
    q=state['queries']
    texts=state['wording']
    vals=temporal(state)
    terms=wordsets(texts[:,1])
    context=wordsets(texts[:,0])
    features=[]
    for j in range(q.shape[1]):
        strings=wordsets(texts[:,j])
        lexical=np.array([(len(a),len(a&b),len(a&c),len(a-c),sum(w.isdigit()for w in a))
                          for a,b,c in zip(strings,terms,context,strict=True)])
        features.append(np.column_stack((vals,lexical,angle(q[:,j],q[:,1]),angle(q[:,j],q[:,0]),
                (texts[:,j]!='').astype(float),np.full(len(q),j),
                q[:,j,::32],(q[:,j]-q[:,1])[:,::64])))
    return np.stack(features,axis=1)


def post_action(z,mode):
    """The same passage necessarily has the same post features, irrespective of the submitting query."""
    p=z['p'].mean(0)
    prob=z[mode]
    active=1.-prob[:,:,-1]
    u=prob[:,:,:-1]
    direction=u-active[:,:,None]*p[:,None]
    j=np.broadcast_to(p.argmax(-1)[:,None,None],(*active.shape,1))
    pre=temporal(z)
    t=pre[:,None,:].repeat(u.shape[1],1)
    aux=[active,u.max(-1),u[:,:,0],u[:,:,-1],np.take_along_axis(u,j,axis=-1)[:,:,0],
          u.argmax(-1),u.argmax(-1)==p.argmax(-1)[:,None],angle(u,p[:,None]),
          np.linalg.norm(direction,axis=-1),np.log1p((z['times'][:,None]-z['time']).clip(min=0)/3600),
          prob.argmax(-1)==u.shape[-1]]
    # No rank and no full-text embedding on the masked path.
    if mode==TEXT:
        aux+=[angle(z['embedding'],z['queries'][:,[1]]),angle(z['embedding'],z['queries'][:,[0]])]
    return np.concatenate([t,np.stack(aux,axis=-1)],axis=-1)


def moments(p,y,m):
    """For step a the realized gain equals a*g - a^2*h at every single old decision."""
    n,k=p.shape[1:]
    assert len(y)==n and m.shape[-1]==k+1
    d=m[None,:,:,:-1]-p[:,:,None,:]*(1-m[None,:,:,-1:])
    err=np.eye(k)[y][None]-p
    return np.stack([(d*err[:,:,None]).sum(-1).mean(0),.5*(d**2).sum(-1).mean(0)],axis=-1)


def gain(x,a):
    return a*x[...,0]-a*a*x[...,1]


def fit_ensemble(x,targets,seed,weights=None):
    assert np.isfinite(x).all()and np.isfinite(targets).all()
    reg=ExtraTreesRegressor(n_estimators=TREES,min_samples_leaf=LEAF,max_features=.5,
              random_state=seed,n_jobs=1,max_depth=9)
    reg.fit(x,targets,sample_weight=weights)
    return reg


def conditional(reg,x):
    raw=reg.predict(x.reshape(-1,x.shape[-1]))
    return raw.reshape(*x.shape[:2],2)


def fraction(v):
    # If all corrections carry zero information, keep the exact unmodified prediction.
    a,b=v[...,0],v[...,1]
    return np.clip(np.divide(a,2*b,out=np.zeros_like(a),where=b>1.e-12),0.,MAX_DELTA)


@dataclass
class History:
    actions:np.ndarray
    observed:np.ndarray
    payoff:np.ndarray
    unique:np.ndarray
    subjects:np.ndarray
    end:np.ndarray


def feedback(t,stage,when,mode):
    assert stage in ('fit','cal')
    z=batch(t,stage)
    visible=z['end']<when
    if not visible.any():return None
    i=z['ix'][visible]
    y=training(t)[i]
    ids=z['passage_id'][visible] if mode==TEXT else z['doc'][visible]
    unique=np.array([[bool(key) and key not in r[:a] for a,key in enumerate(r)]for r in ids])
    pre=pre_action({k:z[k] for k in BEFORE})[visible]
    post=post_action(z,mode)[visible]
    result=moments(z['p'][:,visible],y,z[mode][visible])
    return History(pre,post,result,unique,np.repeat(t,len(i)),z['end'][visible])


@lru_cache(None)
def cohort(stage,when,mode):
    stages=('fit',) if stage=='cal' else ('fit','cal')
    assert stage in ('cal','review')
    hist=[feedback(t,s,when,mode)for t in read(SETUP)['eligible'] for s in stages]
    hist=[x for x in hist if x is not None]
    bank=History(*(np.concatenate([getattr(x,n) for x in hist]) for n in History.__annotations__))
    assert np.max(bank.end)<when
    return bank


def train_policy(stage,when,mode,seed,shuffle=False):
    pool=cohort(stage,when,mode)
    n,q=pool.unique.shape
    order=np.arange(n)
    if shuffle:
        # Shuffle whole feedback packets within each task, preserving all action marginals.
        rg=np.random.default_rng(seed)
        for t in np.unique(pool.subjects):
            ix=np.flatnonzero(pool.subjects==t)
            order[ix]=rg.permutation(ix)
    ry=pool.payoff[order]
    prior=fit_ensemble(pool.actions.reshape(n*q,-1),ry.reshape(n*q,2),seed)
    mask=pool.unique
    weights=np.broadcast_to(1./np.maximum(1.,mask.sum(1))[:,None],mask.shape)
    after=fit_ensemble(pool.observed[mask],ry[mask],seed,weights[mask])
    return prior,after


def decisions(z,models,mode=TEXT):
    pre,post=models
    fore=pre_action({k:z[k]for k in BEFORE})
    means=conditional(pre,fore)
    # A fixed trial size prices a search before the report is seen, against the outside option zero.
    value=gain(means,.25)
    value[z['wording']=='']=-np.inf
    observed=post_action(z,mode)
    v=conditional(post,observed)
    step=fraction(v)
    step[z['doc']=='']=0
    return value,step


def policy(z,values,steps,options,mode=TEXT,allow_stop=True,admit=True,force_keep=False):
    """Offline table lookup. Select without reading a hit, then index only the selected posterior."""
    values=np.asarray(values)
    steps=np.asarray(steps)
    assert values.shape==steps.shape and values.shape[:2]==z['p'].shape[:2]
    allowed=np.array(options)
    j=np.arange(values.shape[1])
    action=allowed[np.argmax(values[:,:,allowed],-1)]
    asked=np.max(values[:,:,allowed],-1)>0 if allow_stop else np.ones_like(action,dtype=bool)
    queried=asked & (z['wording'][j,action]!='')
    observed=queried & (z['doc'][j,action]!='')
    w=np.take_along_axis(steps,action[:,:,None],axis=-1)[:,:,0] if admit else np.full(action.shape,.25)
    w=np.where(observed & ~np.full_like(observed,force_keep),w,0.)
    p=z['p']
    m=z[mode][j,action]
    change=m[:,:,:-1]-p*(1.-m[:,:,-1:])
    updated=np.where(w[:,:,None]>0,p+w[:,:,None]*change,p)
    pred=posterior(z,updated)
    assert np.array_equal(updated[w==0],p[w==0]) and np.array_equal(pred[w==0],z['pred'][w==0])
    return dict(p=updated,pred=pred,request=np.where(queried,action,-1),
               observed=observed,step=w,asked=asked)
