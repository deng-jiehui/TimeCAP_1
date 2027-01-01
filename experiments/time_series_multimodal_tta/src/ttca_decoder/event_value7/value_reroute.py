"""Separate learning the topic, choosing a query, checking its return and changing a classification."""
from value_locate import (SEED,SEEDS,TASKS,ROOT,OUT,Path,sha,read,publish,table,digest,Counter,np,
      monotonic,utc,lru_cache,ArgumentParser,topics,description,BROAD,WRITES,DEPLOY,load,
      slot,KINDS,token,VERSION)
from value_relay import (opinions,priority,experiments,newest,effects,record_ids,settings,MIN)
from value_contracts import (condition,posterior,absent,strict,freeze,review_calibration,phases,EPS,training)
from value_trials import result,pick,mark
from value_last import limit
from value_repeatable import priors
import value_locate,value_relay,value_contracts

TRIAL='relay'
POLICIES={'agent':('replicated','weighted'),'auto':('replicated','any'),'veto':('replicated','related'),
          'direct':('replicated','direct'),'unanimous':('replicated','controlled'),
          'only_language':('none','weighted'),'no_evolution':('first','any'),'random':('shuffled','weighted'),
          'local':('local','weighted'),'no_f1':('brier','weighted'),'no_proper':('score','weighted'),
          'strict':('only_transfer','weighted'),'simple':('local','any'),
          'automatic_score':('score','any'),'automatic_proper':('brier','any')}
FOCUS=('agent','auto','veto')
CHECKS=('always','past','paired','retain','mean','ignore','unverified')
STYLES=('peers','common','raw','year','random')


def policy(t,s,name):
    criterion,edit=POLICIES[name]
    labels=topics(t,s);op=opinions(s)[t]
    if criterion=='first':return np.array([float(j==0)for j in range(len(labels))])
    if criterion=='none':return np.array([q['mean'][0]for q in op])
    return np.array([priority(d,e,criterion,edit)for d,e in zip(labels,op,strict=True)])


def menu(t,s,n):
    return {k:np.broadcast_to(policy(t,s,k),(n,len(topics(t,s))))for k in POLICIES}


@lru_cache(14)
def support(t,s):
    """Commit the historical answer envelope and independent confirmation before every new search."""
    first=limit(t,s)
    memory={};k=len(topics(t,s))
    for stage in phases(s):
        z,_,_,d,m=effects(t,stage)
        keep=z['end']<first
        groups=record_ids(d,m)
        for j,topic in enumerate(topics(t,s)):
            idx=newest(d,groups[tuple(topic['key'])],len(keep))
            yes=keep&(idx>=0)
            old=m['domestic'][idx[yes]]
            memory.setdefault(j,[]).append(old)
    assert len(memory)==k
    values=[np.concatenate(memory[j])for j in range(k)]
    return [np.concatenate((np.zeros_like(x[:1]),x),axis=0)for x in values]


def possible(z,x):
    """Could any previously seen confirmed response change any one of the seed predictions?"""
    p=z['p']
    full=np.broadcast_to(p[:,:,None,:],(*p.shape[:2],len(x),p.shape[-1]))
    q=condition(full,x)
    decision=(z['off'][:,:,None,:]+z['slope'][:,:,None,:]*q).argmax(-1)
    return (decision!=z['pred'][:,:,None]).any(axis=(0,2))


def plan(t,s,z,scores,mode='normal'):
    cols=scores.argmax(1)
    chosen=scores.max(1)>0.
    if mode=='always':return cols,chosen
    mem=support(t,s)
    for j in np.unique(cols[chosen]):
        chosen[cols==j]&=possible(z,mem[j])[cols==j]
    return cols,chosen


def context(t,s):
    z,b,values=load(t,s)
    opt={tuple(d['key']):j for j,d in enumerate(topics(t,s))}
    cross=np.array([opt.get((k,name),-1)for k,name in zip(values['family'],values['issuer'])])
    received=b['access']
    matched=np.where(received>=0,cross[received],-1)
    names={k:i for i,k in enumerate(b['order'])}
    return dict(z=z,b=b,rows=values,actual=matched,names=names,scores=menu(t,s,len(z['ids'])),
            memory=support(t,s),t=t,s=s)


def indices(ctx,how,col):
    names=ctx['names']
    if how in BROAD:return np.full(len(col),names[how],int)
    return np.array([names[slot(how,j)] for j in col])


def execute(ctx,name,offer,how='exact',style='domestic',mode='normal'):
    col,ask=offer
    z,b=ctx['z'],ctx['b'];rows=ctx['rows']
    n=len(col);ix=np.arange(n)
    j=indices(ctx,how,col)
    status=b['status'][ix,j]
    attempted=ask&(status!='stop')
    paid=attempted&np.isin(status,['search','empty'])
    record=b['access'][ix,j]
    observed=paid&(record>=0)
    actual=ctx['actual'][ix,j]
    if how=='exact':assert ((actual==col)|~observed).all()
    # A free request is not assigned the intended source in hindsight. Verify its own historical price.
    usable=observed&(actual>=0)
    if mode!='unverified':
        usable&=ctx['scores'][name][ix,actual]>0.
        if how not in BROAD:usable&=actual==col
    signal=rows[style][record].copy()
    signal[~usable]=0.
    if mode=='mean':
        for a in np.unique(col[usable]):signal[col==a]=ctx['memory'][a].mean(0)
    if mode in ('past','paired'):
        previous=priors(z)
        old=b['access'][previous,j]
        enough=(previous>=0)&(old>=0)&(ctx['actual'][previous,j]==actual)
        usable&=enough
        if mode=='past':signal=rows[style][old].copy()
    if mode=='ignore':usable[:]=False
    if mode=='retain':
        hypotheses=rows['peers'][record]
        same=(signal*hypotheses).sum(-1)>0.
        usable&=same
    p=condition(z['p'],signal,usable.astype(float))
    tile=lambda u:np.broadcast_to(u,z['pred'].shape).copy()
    result_=dict(asked=tile(attempted),request=tile(np.where(paid,j,-1)),observed=tile(observed),
                step=tile(usable.astype(float))*np.any(p!=z['p'],axis=-1),p=p,pred=posterior(z,p))
    strict(z,result_)
    return result_


def suite(t,s):
    ctx=context(t,s)
    z=ctx['z']
    out={'routine':absent(z)}
    strategies={}
    for k,v in ctx['scores'].items():
        strategies[k]=plan(t,s,z,v)
        out[k]=execute(ctx,k,strategies[k])
    for k in FOCUS:
        offer=strategies[k]
        for how in (*KINDS[1:],*BROAD):
            out[k+'_'+how]=execute(ctx,k,offer,how)
            if how in ('experienced','subject','evolve'):
                out[k+'_'+how+'_any']=execute(ctx,k,offer,how,mode='unverified')
        for style in STYLES:out[k+'_'+style]=execute(ctx,k,offer,style=style)
        for mode in CHECKS:
            q=plan(t,s,z,ctx['scores'][k],mode)if mode=='always'else offer
            out[k+'_'+mode]=execute(ctx,k,q,mode=mode)
        auto=strategies['auto'][0]
        paid=out[k]['request'][0]>=0
        for how in ('exact','headline','structured'):
            same=execute(ctx,'auto',(auto,paid),how)
            np.testing.assert_array_equal(same['request'][0]>=0,paid)
            out[k+'_matched_'+how]=same
        for how in ('explore','evolve','randomized'):
            out[k+'_open_'+how]=execute(ctx,k,(offer[0],offer[1]|True),how,mode='unverified')
    return out


def config(s):
    return dict(readers=[sha(token(t,s))for t in TASKS],pricing=settings(s),seed=SEED,seeds=list(SEEDS),
            parents=[sha(Path(x.__file__))for x in (value_locate,value_relay,value_contracts)],
            programs=sha(Path(__file__)),checks=list(CHECKS),focus=list(FOCUS))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    s=p.parse_args().stage
    freeze(TRIAL,s,config(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)
