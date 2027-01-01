"""Price a request before reading, assign bounded adoption afterwards. No decision outcome from the next period."""
from value_dividend import (SEED,SEEDS,TASKS,OUT,Path,sha,digest,publish,table,read,np,utc,monotonic,
   ArgumentParser,Counter,defaultdict,lru_cache,topics,description,state,save_npz,ROOT,VOCAB,access,flag,
   histories,weights,path,BASIC,EXPERT,EPS,STAGES,limit,training,SOURCES,condition,posterior,MIN,possible,
   stats,brier,role,outcomes,mark)
from value_trials import absent,strict,freeze,review_calibration,result,pick,mark as complete
from value_locate import load as alternative,slot,token
from value_relay import written
import value_dividend,value_kinship,value_locate

TRIAL='bidder'
PROGRAM='latent'
VOTES=('initial','different','history','target','prior','expert','plain')


def valid(q):
    return q['used_view'] & q['valid'][None,:]


def reduce_views(x,model,only=False):
    # Do not let a missing view count as a second opinion.
    if only:return x[0]
    return np.where(model[:,None,:],x,np.inf).min(0)


def average(w,a):
    return np.matmul(w[None,:],a)


def fraction(linear,variance):
    return np.divide(linear,2.*variance,out=np.zeros_like(linear),where=variance>EPS).clip(0.,1.)


def scored(w,q,objective,portion=False,only=False,sign=0):
    relevant=q['sign']==sign if sign else 1.
    f=average(w,q['credit']*relevant)
    l=average(w,q['linear']*relevant)
    c=average(w,q['variance']*relevant)
    size=fraction(l,c)if portion else np.ones_like(l)
    gain=size*(l-size*c)
    model=valid(q)
    g=reduce_views(gain,model,only)
    value=reduce_views(f,model,only)
    if objective=='joint':reward=np.where(value>EPS,g,0.)
    elif objective=='f1':reward=value
    elif objective=='proper':reward=g
    else:raise KeyError(objective)
    price=np.where(q['valid'][None,:]&(reward>EPS),reward,0.)
    return price,size[0]


def influence(rows,k):
    if k=='plain':return np.ones_like(rows['semantic'])
    if k=='prior':return rows['semantic'].clip(0.,1.)
    if k=='expert':return rows['literacy'][:,0]
    return rows['query_'+k].clip(0.,1.)


def local(rows,k,pooling):
    a,b=rows[k],rows['uniform']
    if pooling=='local':return a
    if pooling=='blend':return (a+b)*.5
    if pooling=='intersection':return a
    raise KeyError(pooling)


@lru_cache(640)
def quoted(t,s,k,pooling,objective,portion,only,sign):
    h=weights(t,s);q=outcomes(t,s)
    w=local(h,k,pooling)
    price,step=scored(w,q,objective,portion,only,sign)
    if pooling=='intersection':
        old,_=scored(h['uniform'],q,objective,portion,only,sign)
        price=np.sqrt(price*old)
    return price,step


def plan(t,s,feature=PROGRAM,bias='initial',pooling='blend',objective='joint',portion=False,
          only=False,post='take',skip=False,priority=False):
    z,d=access(t,s)
    u=weights(t,s)
    q=outcomes(t,s)
    for key in ('ids',):np.testing.assert_array_equal(z[key],u[key])
    np.testing.assert_array_equal(d['names'],q['archive'])
    key=t,s,feature,pooling,objective,portion,only
    price,size=quoted(*key,0)
    value=price*influence(u,bias)
    if priority:value=value*q['possible']
    who=value.argmax(1)
    i=np.arange(len(who))
    predicted=value[i,who]
    ask=predicted>0.
    if not skip:ask&=q['possible'][i,who]
    # A matched control can always pay for the highest ranked historical address, then still decline.
    fallback=np.broadcast_to(influence(u,bias),price.shape).argmax(1)
    who=np.where(predicted>0.,who,fallback)
    return dict(index=who,ask=ask,value=predicted,keys=key,post=post,
          size=size[i,who],score=price,weight=influence(u,bias),matrix=value)


def response(t,s,choice,method):
    z,d=access(t,s)
    j=choice['index']
    i=np.arange(len(j))
    if method=='exact':
        return d['found'][i,j],d['domestic'][i,j],d['found'][i,j],d['peers'][i,j]
    _,b,returned=alternative(t,s)
    name={u:k for k,u in enumerate(b['order'])}
    group={tuple(r['key']):k for k,r in enumerate(topics(t,s))}
    ix=np.array([name[slot(method,group[tuple(d['names'][k])])] if tuple(d['names'][k])in group
               else -1 for k in j])
    pos=b['access'][i,ix]
    observed=(ix>=0)&(pos>=0)
    same=observed&(returned['issuer'][pos]==d['names'][j,1])&(returned['family'][pos]==d['names'][j,0])
    return observed,returned['domestic'][pos],same,returned['peers'][pos]


def apply(t,s,choice,forced=None,method='exact',masked=False):
    z,d=access(t,s)
    issued=choice['ask'] if forced is None else forced
    j=choice['index'];i=np.arange(len(issued))
    observed,delta,verified,other=response(t,s,choice,method)
    seen=issued&observed
    keep=(choice['value']>0.)&seen&verified
    size=choice['size'].copy()
    if choice['post']=='signed':
        sign=role(z,delta)
        keep&=sign!=0.
        for c in (-1,1):
            price,step=quoted(*choice['keys'],c)
            ok=sign==c
            keep[ok]&=price[i,j][ok]>0.
            size[ok]=step[i,j][ok]
    elif choice['post']=='agree':keep&=(delta*other).sum(-1)>0.
    elif choice['post']!='take':raise KeyError(choice['post'])
    if masked:keep[:]=False
    # Interpolation in probability coordinates. At size 1 copy the original released prediction byte for byte.
    q=condition(z['p'],delta)
    p=np.where((size==1.)[None,:,None],q,z['p']+size[None,:,None]*(q-z['p']))
    p=np.where(keep[None,:,None],p,z['p'])
    def rep(a):return np.broadcast_to(a,z['pred'].shape).copy()
    result=dict(p=p,pred=posterior(z,p),request=rep(np.where(issued,j,-1)),asked=rep(issued),
         step=np.max(abs(p-z['p']),axis=-1),observed=rep(seen))
    strict(z,result)
    return result


def suite(t,s):
    z,d=access(t,s)
    out={'routine':absent(z)}
    def lease(k=PROGRAM,bias='initial',**kw):return plan(t,s,k,bias,**kw)
    def act(*args,**kw):return apply(t,s,lease(*args,**kw))
    agent=lease()
    out['agent']=apply(t,s,agent)
    out['masked']=apply(t,s,agent,masked=True)
    out['always']=apply(t,s,agent,forced=np.ones_like(agent['ask']))
    for key in ('subject','experienced','headline'):
        out[key]=apply(t,s,agent,method=key)
    for k in ('uniform','decision','summary','lexical','clock','latent','pre','projection','agent','placebo'):
        bias='history' if k in BASIC else 'initial'
        out[k+'_bids']=act(k,bias)
        out[k+'_fixed']=act(k,'prior')
        if k in ('uniform','decision','summary'):
            out[k+'_matched']=apply(t,s,lease(k,bias),forced=agent['ask'])
    for bias in ('plain','expert','different','history'):
        out['rank_'+bias]=act(PROGRAM,bias)
    for name,feature,bias in (('learnt',PROGRAM,'initial'),('automatic','summary','history'),
                               ('static','uniform','prior')):
        for control in ('local','intersection'):out[name+'_'+control]=act(feature,bias,pooling=control)
        for rule in ('signed','agree'):out[name+'_'+rule]=act(feature,bias,post=rule)
        for v in ('proper','f1'):out[name+'_'+v]=act(feature,bias,objective=v)
        out[name+'_shrink']=act(feature,bias,portion=True)
        out[name+'_single']=act(feature,bias,only=True)
        out[name+'_feasible']=act(feature,bias,priority=True)
    return out


def settings(s):
    return dict(credit=sha(mark(s)),memory=sha(path(s)),forecasts=sha(flag(s)),seed=SEED,seeds=list(SEEDS),
           reference=sha(written(s)),control=VOCAB,query=PROGRAM,source=sha(Path(__file__)),budget=1,
           parents=[sha(Path(m.__file__))for m in (value_dividend,value_kinship,value_locate)],
           exposures=[sha(token(t,s))for t in TASKS])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=STAGES)
    s=p.parse_args().stage
    freeze(TRIAL,s,settings(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)
