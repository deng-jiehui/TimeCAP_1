"""Estimate the conditional value of acquiring each authorized search, including abstention.

A real-valued answer in [0,1] mixes the two extreme posteriors. The expectation of the answer
under existing information must return the existing distribution, including each non-target class.
"""
from value_expansion import (IDEAS,ROOT,STAMP,informative,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,
       ArgumentParser,monotonic,utc,data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,
       save_npz,fixed,SPEC,training,vote,stats,state,previous,history,controls,posterior,limit,clean,signature,
       moved,reach,BOUND,absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,
       STATION,ARTICLE,VIEW,MIN,periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,
       re,legacy,write,request,REVISION,SYSTEM,LIMIT,verify,CONNECTIONS,SERVICE,ALMANAC,shelf,response,schedule,
       MARKET,REGULAR,aligned,NAMES,VERSIONS,proposals,symbols,reports)
from value_antecedent import groups,feedback,examples,series
from value_expansion import facts,short
import value_expansion,value_antecedent
from value_supplier import NOTE as FEEDS,additional,path as stamped,original
from value_laboratory import key,raw_,DEST,DRAWS,CAPS,codes,LENSES,entries
from value_ledgerday import TRIAL as CALENDAR
from value_broadcast import NOTE as BULLETINS,load as stations,AIR,fields
from value_antecedent import parse,match,prepare
from value_lexicon import END as LEXICON
import value_laboratory,value_supplier,value_broadcast,value_ledgerday,value_lexicon
from scipy.stats import rankdata
from value_tickets import (METAL,EXPLORE,RULES as WROTE,ALL,FORMS,MINUTE,RATES,TIME,EPS,
     REGISTER,COMPLETED,load as tickets)
from value_antecedent import residual
from value_odds import coupling,posterior_,increment
from value_option import prior_value,quality,fast
import value_odds,value_option,value_tickets

SCORES=ROOT/'utility'
TYPES=('trigger','extent')
QUESTIONS=('fit','cal','review')
DEPLOY=QUESTIONS[1:]
RIDGE=1.
CLIP=.01


@lru_cache(21)
def base(t,s,inc='calendar'):
    z=state(t,s)
    if s=='fit'or inc=='routine':return z
    if inc=='complete':return prior(t,s,inc)
    a=pick(result(CALENDAR,t,s),inc)
    np.testing.assert_array_equal(posterior(z,a['p']),a['pred'])
    return z|{k:a[k]for k in ('p','pred')}


@lru_cache(28)
def columns(t,kind):
    meta,pack=tickets(t);n=len(data(t)['ids'])
    k=np.array([r['focus']for r in meta],dtype=int)
    x=np.full((n,len(ALL),len(k)),np.nan)
    for j,row in enumerate(meta):
        u=pack[str(row['receipt'])+'_'+kind]
        for v,arm in enumerate(ALL):
            words=row['choices'][arm]
            if words:x[:,v,j]=u[:,words].max(1)
    return k,x


def train(h,x,ctx,c):
    observed=np.isfinite(x);n=len(x)
    p=h['p'][:,c]
    actual=np.eye(h['p'].shape[1])[h['y']][:,c]
    mu=residual(h['context'],x,np.vstack([h['context'],ctx]),observed)
    unexpected=np.where(observed,x-mu[:n],0.)
    numerator=np.sum(unexpected*(actual-p),axis=0)
    den=np.sum(unexpected**2*p*(1.-p),axis=0)
    seen=observed.sum(0)
    usable=(seen>=MIN)&(np.nansum(x,0)>0)&(np.nansum(1.-x,0)>0)
    theta=np.where(usable,numerator/(den+RIDGE),0.).clip(-BOUND,BOUND)
    return mu[n:].clip(CLIP,1.-CLIP),theta,seen,den,numerator


def mixed(p,a,b,r):
    # Work in ratios to the unchanged prior, avoiding log(0) when the background is certain.
    A=np.exp(a);B=np.exp(b)
    u=r/(1.+p*(A-1.));v=(1.-r)/(1.+p*(B-1.))
    return np.log((u*A+v*B)/(u+v))


def marker(s):return SCORES/s/'complete.json'


def cfg(s):
    return dict(code=sha(Path(__file__)),issues=sha(COMPLETED),speakers=list(ALL),ridge=RIDGE,clip=CLIP,
        kinds=list(TYPES),cap=BOUND,stage=s,seed=SEED,seeds=list(SEEDS),eligibility=sha(STAMP),
        helpers=[sha(Path(q.__file__))for q in (value_odds,value_option,value_tickets)])


def compute(t,s):
    h,z=history(t,s);old=previous_indices(h,z)
    n=len(z['ix']);m=len(tickets(t)[0]);pre=len(h['ix'])
    assert np.all(data(t)['times'][old]<z['times'])
    out=dict(ix=z['ix'],ids=z['ids'],pre=old)
    for mode in TYPES:
        c,x=columns(t,mode);out['focus']=c
        observed=x[h['ix']].reshape(pre,-1)
        if not len(c)or t not in informative():continue
        mu,beta,total,risk,strength=train(h,observed,controls(z),np.tile(c,len(ALL)))
        out[mode+'_mu']=mu.reshape(n,len(ALL),m).transpose(1,0,2)
        for k,v in dict(beta=beta,total=total,risk=risk,fit=strength).items():
            out[mode+'_'+k]=v.reshape(len(ALL),m)
    return out


def build(stages):
    for s in stages:
        f=marker(s);params=cfg(s);tic=monotonic()
        if f.exists():
            for t in TASKS:load(t,s)
            continue
        assert not (OUT/'frozen.json').exists()
        files={}
        for t in TASKS:
            n=f.parent/(t+'.json');p=n.with_suffix('.npz')
            if not n.exists():
                dt=monotonic();pack=compute(t,s)
                if not p.exists():save_npz(p,**pack)
                else:
                    with np.load(p,allow_pickle=False)as src:
                        for k in pack:np.testing.assert_equal(pack[k],src[k])
                publish(n,dict(cfg=params,checksum=sha(p),seconds=monotonic()-dt,utc=utc()))
            item=read(n);assert item['cfg']==params and item['checksum']==sha(p)
            files[t]=sha(n)
            print(utc(),s,t,round(monotonic()-tic,2))
        publish(f,dict(cfg=params,files=files,seconds=monotonic()-tic,utc=utc()))


@lru_cache(21)
def load(t,s):
    f=marker(s);m=read(f);n=f.parent/(t+'.json');p=n.with_suffix('.npz');info=read(n)
    assert m['cfg']==info['cfg']==cfg(s)and sha(n)==m['files'][t]and sha(p)==info['checksum']
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    np.testing.assert_array_equal(state(t,s)['ids'],d['ids'])
    return d


def pre(z,d,writer,mode,style='aligned'):
    c=d['focus'];v=ALL.index(writer)
    theta=d[mode+'_beta'][v]
    if style=='aligned':theta=theta.clip(min=0.)
    elif style=='contrary':theta=theta.clip(max=0.)
    elif style!='signed':raise ValueError(style)
    mu=d[mode+'_mu'][v]
    reverse=theta<0.
    mu=np.where(reverse,1.-mu,mu)
    p=z['p'][:,:,c]
    hit,miss=coupling(p,mu,abs(theta))
    return c,mu,theta,hit,miss


def observe(z,d,answers,writer,mode,style='aligned',counter='normal'):
    c,mu,theta,a,b=pre(z,d,writer,mode,style)
    x=answers[:,ALL.index(writer)];seen=np.isfinite(x)
    r=np.where(theta<0.,1.-x,x)
    r=np.where(seen,r,mu)
    if counter=='invert':r=1.-r
    if counter=='hidden':r=mu
    delta=mixed(z['p'][:,:,c],a,b,r)
    if counter=='naive':delta=theta*np.where(seen,x-.5,0.)*2.
    delta=np.where(seen&(abs(delta)>EPS),delta,0.)
    assert abs(delta).max()<=BOUND+EPS and np.isfinite(delta).all()
    return delta,seen,x


def response_(t,s,v,mode,style,inc,channel='normal'):
    z=base(t,s,inc);d=load(t,s)
    method=channel if channel in ('strict','excerpt')else mode
    ix=d['pre'if channel=='previous'else'ix']
    raw=columns(t,method)[1][ix]
    return observe(z,d,raw,v,mode,style,channel)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',nargs='+',choices=QUESTIONS);build(p.parse_args().stages)
