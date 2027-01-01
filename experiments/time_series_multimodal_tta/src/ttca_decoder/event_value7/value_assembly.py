"""Joint evidence update. Separate what can be known before, during and after a lookup.

Likelihoods are fit on a settled prefix. For a search plan, we also replay that
likelihood on the next settled tranche, comparing the change to the original and to
the same fields from the previous issue. This is training feedback, not a test.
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

from value_caucus import (OFFICE,PLAN,PREFIX,NUM,DRAWS,REPORTS,TEMPER,support,statistics,
        sort_value,one_per,term,chances,key,pairs,raw,requests)
from value_voices import (RESOLVED,answers,OTHER,GROUPS,MIXED,DENSE,FILTER)
import value_caucus,value_voices

from value_convene import (CONFIG,WRITER,TRAIN,DIRECT,FITTED,AUTO,WRITTEN,BUDGET,MAXPATH,STRICT,
        STYLES,SPECIAL,PATHS,BETA,parameters,schedule,proposals)
import value_convene

FOLDER=HOUSE/'actions'
STYLE='replica'
RATES=('replica','utility','timely','decision','precise','agree','always')
COST='expectation'
ROLES=('claim','counter')
PAY='paid'
PRIMARY='calendar'
MINIMUM=1.e-8
READERS=('joint','separate','project')
SIDES=('none','now','past')
SCALE=1.


@lru_cache(28)
def settled(t,s):
    h,z=history(t,s);r=witnesses(t,s)
    np.testing.assert_array_equal(h['ix'],r['origin'])
    return r,h,z


def fit(x,y,p,reg=REG):
    # Dense tiny information matrix, including the correlation between queried measurements.
    n,m=x.shape;k=p.shape[1]
    cov=class_covariance(p)
    grad=x.T@(np.eye(k)[y]-p)
    grams=((x[:,:,None]*x[:,None,:]).reshape(n,-1).T@cov.reshape(n,-1))
    H=grams.reshape(m,m,k,k).transpose(0,2,1,3).reshape(m*k,m*k)
    return np.linalg.solve(H+reg*np.eye(m*k),grad.ravel()).reshape(m,k)


def clip(x,bound=BOUND):
    # Bound the maximum change in any pair of log odds, including at a missing release.
    return x/np.maximum(1.,np.ptp(x,axis=-1,keepdims=True)/bound)


def response(x,beta,ok):
    assert x.shape==ok.shape and not np.any(x[~ok])
    delta=x@beta
    assert np.all(np.isfinite(delta))
    return delta


@lru_cache(4096)
def model(t,s,ids,kind='joint'):
    d,h,z=settled(t,s)
    x=d['fit'][:,ids]
    if kind=='separate':b=d['beta'][list(ids)]
    else:b=fit(x,h['y'],h['p'])
    np.testing.assert_allclose(b.sum(1),0.,atol=1.e-6)
    return b


def project(x,a,b):
    # Keep the same overall scale for direct competition between the leading two classes.
    contrast=np.eye(x.shape[1])[a]-np.eye(x.shape[1])[b]
    return (x@contrast)[:,None]*contrast*.5


@lru_cache(8192)
def prediction(t,s,ids,kind='joint',when='now'):
    assert ids and len(set(ids))==len(ids)<=BUDGET
    r=witnesses(t,s);n=len(r['ids'])
    beta=model(t,s,ids,kind)
    x=r['past'if when=='past'else'now'][:,ids]
    valid=r['was'if when=='past'else'seen'][:,ids]
    return response(x,beta,valid),valid


def offer(t,s,ids,a,b,kind='joint',when='now',scale=SCALE):
    d,valid=prediction(t,s,ids,kind,when)
    if kind=='project':d=project(d,a,b)
    if when=='none':d=np.zeros_like(d)
    return clip(scale*d),valid


def choice(z,d):
    q=moved(z['p'],d)
    return q,posterior(z,q)


def possible(z,deltas):
    # Compare the current decision boundary with reachable log-odds changes from *older* issues.
    # This upper bound never consumes the actual current reading.
    boost=np.exp(np.max(deltas[:,:,None]-deltas[:,None,:],axis=0))
    p=z['p']
    lo=p/np.maximum(np.einsum('snk,kl->snl',p,boost),BETA)
    hi=p/np.maximum(np.einsum('snk,kl->snl',p,1./boost.T),BETA)
    m=z['off'];v=z['slope']
    best=np.take_along_axis(m+v*lo,z['pred'][...,None],-1)
    score=np.where(np.eye(p.shape[-1])[z['pred']]>0.,-np.inf,m+v*hi)
    return np.any(score>best+MINIMUM,axis=(0,2))


def describe(z,a,b,q,start,y):
    r=posterior(z,q);k=q.shape[-1]
    p=z['p'];before=z['pred']
    gain=(brier(p[:,start],y)-brier(q[:,start],y)).mean(0)
    f=(fast(r[:,start,None],y,k)-fast(before[:,start,None],y,k)).mean()
    base_good=vote(before[:,start],k)==y;good=vote(r[:,start],k)==y
    return gain,f,good&~base_good,~good&base_good


@lru_cache(32)
def settled_mask(t,u,s):
    r,h,z=settled(t,u);y=training(t);selected=z['end']<limit(t,s)
    assert max(z['end'][selected])<limit(t,s)
    return selected,y[z['ix'][selected]]


def observe(t,u,s,ids,a,b,kind):
    r,h,z=settled(t,u);selected,actual=settled_mask(t,u,s)
    shift,reported=offer(t,u,ids,a,b,kind)
    older,recorded=offer(t,u,ids,a,b,kind,'past')
    q,_=choice(z,shift);old,_=choice(z,older)
    gain,correct,fix,harm=describe(z,a,b,q,selected,actual)
    loss=describe(z,a,b,old,selected,actual)[0]
    available=(reported&recorded).all(1)[selected]
    side=shift[selected,a]-shift[selected,b]
    role=current(z)[0][selected]==a
    active=(side!=0.)
    favorable=side>0.
    time=gain-loss
    return dict(n=len(actual),g=gain.sum(),older=loss.sum(),disp=np.square(gain).sum(),
               common=(time*available).sum(),matched=available.sum(),f=correct,yes=gain[favorable].sum(),
               no=gain[~favorable].sum(),fix=fix.sum(),harm=harm.sum(),used=active.sum(),aligned=(gain*role).sum(),
               agree=gain[favorable==role].sum(),disagree=gain[favorable!=role].sum())


@lru_cache(8192)
def evidence(t,s,ids,a,b,kind):
    rows=[observe(t,q,s,ids,a,b,kind)for q in periods(s)]
    h={k:float(sum(r[k]for r in rows))for k in rows[0]}
    h['f']/=len(rows)
    return h


def fee(h,rule):
    g=h['g'];old=h['older']
    if rule=='always':return 1.
    if rule not in RATES:raise ValueError(rule)
    if g<=MINIMUM:return 0.
    if rule in ('timely','replica','precise')and (g<=old or h['common']<=MINIMUM):return 0.
    if rule in ('replica','decision','precise')and h['f']<=MINIMUM:return 0.
    if rule=='precise'and h['fix']<=h['harm']:return 0.
    if rule=='agree'and h['aligned']<=MINIMUM:return 0.
    return g/(1.+np.sqrt(h['disp']))


def select(t,s,z,ids,a,b,rule,kind,pre):
    if not ids:return np.zeros(len(z['ids']),bool)
    h=evidence(t,s,ids,a,b,kind)
    if fee(h,rule)<=MINIMUM:return np.zeros(len(z['ids']),bool)
    if pre=='all':return np.ones(len(z['ids']),bool)
    if pre=='reach':return reach(z)
    assert pre==COST
    r,old,_=settled(t,s)
    d=r['fit'][:,ids]@model(t,s,ids,kind)
    if kind=='project':d=project(d,a,b)
    return possible(z,clip(d))


def authorize(h,d,post,a,b,raw=None):
    if post=='open':return np.ones(len(d),bool)
    if post=='keep':return np.zeros(len(d),bool)
    if post=='direction':return np.where(d[:,a]>d[:,b],h['yes'],h['no'])>MINIMUM
    if post=='decision':return np.where(d[:,a]>d[:,b],h['agree'],h['disagree'])>MINIMUM
    if post=='consensus':
        assert raw is not None
        x=raw[:,:,a]-raw[:,:,b]
        amount=(abs(x)>MINIMUM).sum(1)
        return (abs(np.sign(x).sum(1))==amount)&(amount>1)
    if post=='support':return d[:,a]>d[:,b]
    if post=='challenge':return d[:,a]<d[:,b]
    raise KeyError(post)


def delta(t,s,ids,a,b,kind,post,when,scale=SCALE):
    d,seen=offer(t,s,ids,a,b,kind,when,scale)
    raw=None
    if post=='consensus':
        raw=np.stack([offer(t,s,(i,),a,b,kind,when)[0]for i in ids],axis=1)
    ok=authorize(evidence(t,s,ids,a,b,kind),d,post,a,b,raw)
    return np.where(ok[:,None],d,0.),seen
