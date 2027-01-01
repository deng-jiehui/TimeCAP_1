"""Credit runs over past, resolved search traces. Never train on each chosen column as if it were a new outcome."""
from value_response import (TASKS,SEED,SEEDS,OUT,Path,sha,digest,Counter,np,defaultdict,ArgumentParser,
       read,publish,table,monotonic,utc,posterior,absent,strict,publication,context,load,stamp,phases,
       condition,pay,training,lead,identity,DEPLOY,FAMILIES,FREE,BASE,EPS,VIEWS,ALL_AGENT,ALL_AUTO,
       freeze,review_calibration,priors,AREA)
from value_repeatable import periods,similarity
from value_native import translate
from value_news import same_cost
from value_credit import FIXED,GENERATED
from value_debate import FROZEN,TRAINED
from functools import lru_cache
import value_response,value_credit,value_repeatable,value_news
from value_valid import note as validated

TRIAL='timed'
RATES=np.array([0.,.5,1.])
REG=8.
MACHINE=FAMILIES[:3]
LANGUAGE=FAMILIES[3:]
NOVICE=(*LANGUAGE[:1],'unrestricted','initial','different')
KNOWLEDGE=('informed','trained')
ALL_MACHINE=ALL_AUTO+MACHINE
ALL_LANGUAGE=ALL_AGENT+LANGUAGE+FREE
CANDIDATES=dict(agent=ALL_LANGUAGE,auto=ALL_MACHINE,joint=(*ALL_LANGUAGE,*ALL_MACHINE),
            trained=KNOWLEDGE,novice=NOVICE,script=MACHINE,new=LANGUAGE,free=FREE,former=ALL_AGENT,
            prior=ALL_AUTO,open=('initial','different','unrestricted','trained'),
            narrow=('target','history','public'))
POLICIES=('agent','trained','auto','new','script','joint','free','novice','former','prior','narrow',
          'open','write','informed','specific','catalogue','technical','unrestricted','initial','history','target')
VARIANTS=('global','local','strict','several','direct','scramble','hours','others','release','mean',
        'consistent','proper','literal','hard','flat','permuted','no_decline','at_issue')
COMPARE=('agent','trained','new','auto','script','joint')


def key(d):
    if d['topic'] is not None:return d['mode']+'-'+identity(*d['topic'])
    return d['arm']


def space(z):return np.column_stack([context(z),lead(z)])


def signals(t,s,view,loader):
    z,a,defs,d=loader(t,s)
    access=d['access']
    valid=(access>=0)&d[view+'_ok'][access]
    shift=np.where(valid[...,None],d[view][access],0.)
    assert np.isfinite(shift).all()
    return z,a,defs,shift,valid


def reward(z,y,change,rule):
    p=z['p'][:,:,None,None,:]
    shift=change[:,:,None,:]*RATES[:,None]
    before=np.broadcast_to(p,(len(p),*shift.shape))
    q=condition(before,shift,1.)
    values=pay(z,y,q,rule)
    assert (values[...,0]==0.).all()and (values[(change==0.).all(-1)]==0.).all()
    return values


def archive(t,s,defs,view,rule,permuted,loader):
    current=loader(t,s)[0]
    start=current['times'].min()
    data=defaultdict(list)
    for earlier in phases(s):
        z,a,labels,raw,good=signals(t,earlier,view,loader)
        idx=z['end']<start
        assert idx.any()and not set(current['ids'])&set(z['ids'])
        keys={key(d):i for i,d in enumerate(labels)}
        assert len(keys)==len(labels)
        cols=np.array([keys.get(key(d),-1) for d in defs])
        n,m=len(idx),len(cols)
        valid=(cols>=0)&good[:,cols]
        shift=np.where(valid[...,None],raw[:,cols],0.)
        u={k:(z[k][:,idx])for k in ('p','pred','off','slope')}
        y=training(t)[z['ix'][idx]]
        if permuted:y=np.random.default_rng(SEED).permutation(y)
        outcomes=reward(u,y,shift[idx],rule)
        stuff=dict(x=space(z)[idx],valid=valid[idx],delta=shift[idx],end=z['end'][idx],times=z['times'][idx],
            ids=z['ids'][idx],pay=outcomes)
        for k,v in stuff.items():data[k].append(v)
    h={k:np.concatenate(v) for k,v in data.items()}
    assert h['end'].max()<start and len(set(h['ids']))==len(h['ids'])
    return h


def return_by(w,r):
    return (w@r.reshape(len(r),-1)/(REG+w.sum(-1,keepdims=True))).reshape((len(w),*r.shape[1:]))


def contribution(w,pay_,masks):
    return np.minimum.reduce([return_by(w*use,pay_)for use in masks])


def prepare(t,s,version='one',loader=load,store=None):
    view=version if version in VIEWS else 'one'
    z,a,defs,signal,ok=signals(t,s,view,loader)
    method=version if version in ('proper','literal','hard')else 'joint'
    sig=(view,method,version=='permuted')
    if store is None:store={}
    if sig not in store:store[sig]=archive(t,s,defs,*sig,loader)
    h=store[sig]
    mask=periods(h['times'],h['end'],version=='consistent')
    weights=similarity(space(z),h['x'])if version!='flat'else np.ones((len(z['ix']),len(h['ids'])))
    value=contribution(weights,h['pay'],mask)
    score=value.max(-1)
    permission=np.asarray([d['status']in ('dynamic','search') for d in defs])
    for j,d in enumerate(defs):
        if d['topic']is not None:score[:,j]*=lead(z)[:,0]==d['topic'][2]
    score[:,~permission]=-np.inf
    score[(score<EPS)&np.isfinite(score)]=0.
    return dict(z=z,defs=defs,signal=signal,ok=ok,a=a,view=view,version=version,price=value,
               score=score,history=h,weights=weights,mask=mask)


def choose(ctx,kind,policies=CANDIDATES):
    choices=policies.get(kind,(kind,))
    available=[j for j,d in enumerate(ctx['defs'])if d['mode'] in choices]
    assert len(available)
    scores=ctx['score'][:,available]
    return np.asarray(available)[scores.argmax(-1)],scores.max(-1)>EPS


def rate(ctx,col,valid,issued=False):
    idx=np.arange(len(col))
    if issued:return RATES[ctx['price'][idx,col].argmax(-1)]*valid
    h=ctx['history']
    delta=ctx['signal'][idx,col]
    out=np.zeros(len(col))
    for j in np.unique(col[valid]):
        which=np.flatnonzero(valid&(col==j))
        match=similarity(delta[which],h['delta'][:,j],1.)
        w=ctx['weights'][which]*match*h['valid'][:,j]
        gain=contribution(w,h['pay'][:,j],ctx['mask'])
        out[which]=RATES[gain.argmax(-1)]
    return out


def apply(ctx,col,ask,mode='normal'):
    z=ctx['z']
    if mode=='normal':mode=ctx['version']
    tried,paid,seen,ok=publication(ctx,col,ask)
    step=rate(ctx,col,ok,mode=='at_issue')
    if mode=='no_decline':step=ok*1.
    if mode=='ignore':step*=0.
    d=ctx['signal'][np.arange(len(col)),col]
    if mode in ('paired','previous'):
        old=priors(z)
        step*=ok[old]&(old>=0)
        if mode=='previous':d=d[old]
    p=condition(z['p'],d,step)
    repeat=lambda v:np.broadcast_to(v,z['pred'].shape).copy()
    item=dict(p=p,pred=posterior(z,p),asked=repeat(tried),observed=repeat(seen),
              request=repeat(np.where(paid,col,-1)),step=repeat(step)*np.any(p!=z['p'],axis=-1))
    strict(z,item)
    return item


def words(ctx,col,which):
    """Hold the underlying topic and decision time fixed. A free query has no assigned topic."""
    pattern={}
    for j,d in enumerate(ctx['defs']):
        if d['topic']is not None:pattern[d['mode'],tuple(d['topic'])]=j
    out=col.copy()
    for i,j in enumerate(col):
        topic=ctx['defs'][j]['topic']
        if topic is not None:out[i]=pattern[which,tuple(topic)]
    return out


def suite(t,s):
    cache={}
    main=prepare(t,s,store=cache)
    out={'routine':absent(main['z'])}
    for name in POLICIES:
        col,ask=choose(main,name)
        out[name]=apply(main,col,ask)
        if name not in COMPARE:continue
        out[name+'_all']=apply(main,col,ask|True)
        for mode in ('paired','previous','ignore','no_decline','at_issue'):
            out[name+'_'+mode]=apply(main,col,ask,mode)
        for key_ in ('auto','history','target','public','narrow','script','new','former'):
            other=choose(main,key_)[0]
            if key_ in ('auto','history','target','public','narrow','script'):
                paid=same_cost(main,col,ask,other)
            else:paid=publication(main,col,ask)[1]
            out[name+'_at_'+key_]=apply(main,other,paid)
        if name in ('new','script'):
            for entry in FAMILIES:
                other=words(main,col,entry)
                paid=publication(main,col,ask)[1]
                out[name+'_words_'+entry]=apply(main,other,paid)
    for version in VARIANTS:
        if version in ('at_issue','no_decline'):continue
        ctx=prepare(t,s,version,store=cache)
        for key_ in COMPARE:
            out[version+'_'+key_]=apply(ctx,*choose(ctx,key_))
            if version in ('release','mean','others','hours'):
                out[key_+'_only_'+version]=apply(ctx,*choose(main,key_))
    return out


def config(s):
    return dict(inputs=[sha(validated(u))for u in (*phases(s),s)],views=list(VIEWS),
          versions=list(VARIANTS),reader=sha(Path(value_response.__file__)),code=sha(Path(__file__)),
          labels=sha(Path(value_credit.__file__)),seeds=list(SEEDS),seed=SEED,stage=s,levels=RATES.tolist())


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    s=p.parse_args().stage
    freeze(TRIAL,s,config(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)
