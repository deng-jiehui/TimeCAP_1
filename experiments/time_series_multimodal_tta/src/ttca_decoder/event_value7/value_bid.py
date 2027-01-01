"""Ask for a verifiable observation only when a plausible answer could matter, with an explicit no-op."""
from value_consistency import (TASKS,SEED,SEEDS,sha,Path,digest,read,np,Counter,defaultdict,lru_cache,
               AREA,OUT,ArgumentParser,previous,records,stamp,combined,subject,innovation,state,EPS,REG,raw)
from value_native import (joint,unique,DEPLOY,priors,posterior,absent,strict,publication,translate,
               same_cost,ask,freeze,review_calibration,names,features,lead,similarity,ALL_AGENT,ALL_AUTO)
from value_contrast import condition
from value_ground import parent
import value_consistency,value_native,value_contrast

TRIAL='bid'
POWERS=('global','strict','family','ordinary','local','mean','calibrator','random','ranking','flat')
CASES=('agent','auto','joint','editor','catalog','naive','prepared','focus','words','explore','script')
PRIMARY=('agent','auto','joint')
QUANTILES=np.arange(.025,1.,.05)


@lru_cache(28)
def load(t,s):
    z,a,defs=joint(t,s)
    d=unique(t,s)
    refs=np.where(d['access']>=0,d['ref'][d['access']],'')
    return z,a,defs,refs


def level(r,rule):
    if rule=='strict':return float(r['global_tail']<=.05)
    if rule=='ordinary':return 1.
    if rule=='family':return float(r['local_tail']<=.05)
    if rule=='local':return r['local']
    return r['global']


def tilt(p,d):
    return condition(p,d,1.)


def utility(z,r,beta):
    # The field values used here are quantiles of older settled reports alone.
    if beta==0.:return np.zeros((len(z['ix']),2))
    x=state(z)
    raw=np.quantile(r['levels'],QUANTILES,method='inverted_cdf')
    change=beta*innovation(r,x[:,None,:],raw)
    delta=change[...,None]*np.eye(z['p'].shape[-1])[r['outcome']]
    p=np.broadcast_to(z['p'][:,:,None,:],(len(z['p']),*delta.shape))
    q=tilt(p,delta)
    u=z['off'][:,:,None,:]+q*z['slope'][:,:,None,:]
    fixed=np.take_along_axis(u,z['pred'][:,:,None,None],axis=-1)[...,0]
    gain=np.maximum(u.max(-1)-fixed,0.).mean((0,-1))*64.
    ranking=.5*np.square(p-q).sum(-1).mean((0,-1))
    return np.column_stack([gain,ranking])


def geometry(z):return np.column_stack([features(z),lead(z)])


def background(z,defs,rules,history,flat):
    # All decisions use old retrieval logs only. Identical current input gets an identical bid.
    count=np.zeros((len(z['ix']),len(defs),len(rules)))
    denom=np.full(count.shape[:2],REG)
    current=names(defs)
    index={g:j for j,g in enumerate(rules)}
    facts=combined()['facts']
    for old,_,inventory,refs in history:
        keys=names(inventory)
        here=[j for j,k in enumerate(current)if k in keys]
        there=[keys.index(current[j])for j in here]
        assert len(set(old['ids'])&set(z['ids']))==0
        use=old['end']<z['times'].min()
        w=np.ones((len(z['ix']),len(use))) if flat else similarity(geometry(z),geometry(old))
        w=w*use
        denom[:,here]+=w.sum(-1,keepdims=True)
        data=refs[:,there]
        mapping={}
        for key in set(data[use].ravel())-{''}:
            f=facts[key];group=subject(f)
            if group in rules and rules[group]['key']in f['fields']:mapping[key]=index[group]
        available=np.fromiter((mapping.get(ref,-1)for ref in data.ravel()),int).reshape(data.shape)
        for k in range(len(index)):
            count[:,here,k]+=w@(available==k)
    return count/denom[...,None]


def opportunity(z,defs,rules,hits,mode):
    if not rules:return np.zeros((len(z['ix']),len(defs)))
    measures=np.stack([utility(z,r,r['rate'])for r in rules.values()],axis=1)
    u=measures[...,0]
    if mode=='ranking':u=measures[...,1]
    if mode=='calibrator':u=u+measures[...,1]
    if mode=='mean':u=np.broadcast_to(np.array([r['mean_square']*r['rate']**2 for r in rules.values()]),u.shape)
    score=np.einsum('nmg,ng->nm',hits,u)
    assert np.isfinite(score).all()and (score>=0.).all()
    return score


def evidence(z,refs,rules):
    n,m=refs.shape
    k=z['p'].shape[-1]
    signal=np.zeros((n,m,k))
    ok=np.zeros((n,m),bool)
    facts=combined()['facts']
    x=state(z)
    trace=defaultdict(dict)
    for idx,key in enumerate(refs.ravel()):
        if not key:continue
        i,j=divmod(idx,m)
        f=facts[key];group=subject(f)
        if group not in rules:continue
        r=rules[group]
        if r['key']not in f['fields']:continue
        assert f['time']<z['times'][i]
        v=f['fields'][r['key']]
        assert np.isfinite(v)
        trace[group].setdefault((i,v),[]).append(j)
    for group,points in trace.items():
        r=rules[group]
        indices,values=map(np.asarray,zip(*points))
        change=innovation(r,x[indices],values)*r['rate']
        for (i,_),result,cols in zip(points,change,points.values()):
            signal[i,cols,r['outcome']]=result
            ok[i,cols]=True
    return signal,ok


def prepare(t,s,mode='global',reader=load,reuse=None):
    keep={}if reuse is None else reuse
    z,a,defs,refs=reader(t,s)
    fit='negative'if mode=='random'else 'learn'
    spec=records(s)[fit][t]
    assert spec['until']<spec['before']==z['times'].min()
    keys={r['group']:dict(r,rate=level(r,mode))for r in spec['rules']}
    id_=(fit,mode=='flat')
    if id_ not in keep:
        old=[reader(t,phase)for phase in previous(s)]
        keep[id_]=background(z,defs,keys,old,mode=='flat')
    hits=keep[id_]
    score=opportunity(z,defs,keys,hits,mode)
    allowed=np.array([d['status']in ('dynamic','search')for d in defs])
    score[:,~allowed]=-np.inf
    score[(score<=EPS)&np.isfinite(score)]=0.
    # Everything above is immutable before observing any current response.
    chosen={k:v for k,v in keys.items()if v['rate']>0. and v['slope']!=0.}
    signal,ok=evidence(z,refs,chosen)
    return dict(z=z,a=a,defs=defs,score=score,signal=signal,ok=ok,refs=refs,groups=chosen,prices=hits)


def apply(ctx,col,search,mode='real'):
    z=ctx['z'];i=np.arange(len(col))
    tried,paid,seen,valid=publication(ctx,col,search)
    d=ctx['signal'][i,col]
    if mode=='masked':valid[:]=False
    if mode in ('past','paired'):
        old=priors(z)
        valid=valid&valid[old]&(old>=0)
        if mode=='past':d=d[old]
    if mode=='negate':d=-d
    p=condition(z['p'],d,valid.astype(float))
    repeat=lambda v:np.broadcast_to(v,z['pred'].shape).copy()
    item=dict(p=p,pred=posterior(z,p),asked=repeat(tried),observed=repeat(seen),
              request=repeat(np.where(paid,col,-1)),step=repeat(valid*1.)*np.any(p!=z['p'],axis=-1))
    strict(z,item)
    return item


def suite(t,s):
    reuse={}
    ctx=prepare(t,s,reuse=reuse)
    out={'routine':absent(ctx['z'])}
    for key in CASES:
        j,insist=ask(ctx,key)
        out[key]=apply(ctx,j,insist)
        if key not in PRIMARY:continue
        for mode in ('masked','paired','past','negate'):
            out[key+'_'+mode]=apply(ctx,j,insist,mode)
        out[key+'_all']=apply(ctx,j,insist|True)
        for alt in ('auto','target','public','history','naive'):
            m=ask(ctx,alt)[0]
            clock=same_cost(ctx,j,insist,m)
            out[key+'_at_'+alt]=apply(ctx,m,clock)
        for i,w in enumerate(('headline','common','terms','base','lessons','repaired')):
            k=translate(ctx,j,i)
            paid=publication(ctx,j,insist)[1]
            if i<3:same_cost(ctx,j,insist,k)
            out[key+'_words_'+w]=apply(ctx,k,paid)
    for variant in POWERS[1:]:
        c=prepare(t,s,variant,reuse=reuse)
        for key in PRIMARY:out[variant+'_'+key]=apply(c,*ask(c,key))
    return out


def config(s):
    return dict(program=sha(Path(__file__)),parents=[sha(Path(m.__file__))for m in
            (value_consistency,value_native,value_contrast)],seed=SEED,seeds=list(SEEDS),split=s,
            material=[sha(raw(p))for p in (*previous(s),s)],rules=sha(stamp(s)),
            levels=list(POWERS),quadrature=QUANTILES.tolist(),reserve=REG)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    s=p.parse_args().stage
    freeze(TRIAL,s,config(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)
