"""At issue time price the incremental value of alternate questions. At return time compare against keeping."""
from value_reroute import (SEED,SEEDS,TASKS,ROOT,OUT,Path,sha,read,publish,table,digest,Counter,np,monotonic,utc,
          lru_cache,ArgumentParser,topics,DEPLOY,load,slot,KINDS,token,VERSION,opinions,newest,effects,record_ids,
          condition,posterior,absent,strict,freeze,review_calibration,phases,EPS,training,mark,pick,result,limit,
          priors,possible,context,policy,TRIAL as PARENT)
from value_practice import prior,recovery,receipt,FORMULATIONS
from value_contracts import reward,RATES,REG,space
from value_consequence import similarity,KERNEL
from value_data import vote
import value_reroute,value_practice,value_contracts

TRIAL='switch'
PLANS=('agent','auto','veto','local','simple','random','no_f1','no_proper','automatic_score','automatic_proper')
EVAL=('agent','auto')
COST=('topic','static','uniform','ungated','no_omit','profit','utility','conditional')
DECLINE=('refuse','unconditional','proper','literal','labeled','always','masked','past','paired','transfer')
WORDS=('trained','aware','title','feedback','subject','exact')


def support(t,s):
    items=topics(t,s)
    cutoff=limit(t,s)
    examples=[]
    for part in phases(s):
        z,_,_,d,m=effects(t,part)
        prev=record_ids(d,m)
        ix=z['end']<min(cutoff,limit(t,'cal')if part=='fit'else cutoff)
        pos=np.column_stack([newest(d,prev[tuple(q['key'])],len(ix))[ix]for q in items])
        delta=np.where((pos>=0)[...,None],m['domestic'][pos],0.)
        y=training(t)[z['ix'][ix]]
        u={k:z[k][:,ix]for k in ('p','off','slope','pred')}
        values={key:reward(u,y,delta,key)for key in ('joint','proper','literal')}
        candidate=condition(u['p'][:,:,None,:]+np.zeros_like(delta),delta)
        actions=(u['off'][:,:,None,:]+u['slope'][:,:,None,:]*candidate).argmax(-1)
        examples.append(dict(ids=z['ids'][ix],end=z['end'][ix],clock=z['times'][ix],state=space(z)[ix],
                  valid=pos>=0,delta=delta,**values,old=u['pred'].transpose(1,0),revised=actions.transpose(1,2,0)))
    h={k:np.concatenate([r[k]for r in examples])for k in examples[0]}
    past=prior(t,s)
    np.testing.assert_array_equal(h['ids'],past['ids'])
    assert max(h['end'])<cutoff and len(set(h['ids']))==len(h['ids'])
    return h


def build(t,s):
    ctx=context(t,s)
    z=ctx['z'];h=support(t,s)
    ctx['h']=h
    ctx['weights']=similarity(space(z),h['state'])
    ctx['feasible']=np.column_stack([possible(z,x)for x in ctx['memory']])
    ctx['programs'],ctx['receipts']=recovery(t,s)
    ctx['capable']=np.array([max(r['experienced'],r['subject'])/max(1,r['available'])for r in ctx['receipts']])
    return ctx


def offer(ctx,name,style='topic'):
    h=ctx['h'];w=ctx['weights']
    prior_=ctx['scores'][name].copy()
    scores=prior_.copy()
    # Prior ranking is completely historical. Conditional returns use neither the current article nor its existence.
    if style not in ('static','uniform'):
        vals=h['joint'if style=='utility'else 'proper'][:,:,-1]
        estimate=(w@vals)/(w.sum(-1,keepdims=True)+REG)
        base=np.maximum(EPS,h['proper'][:,:,-1].mean(0))
        locally=np.maximum(0.,estimate)
        if style=='profit':scores=locally*(prior_>0.)
        elif style=='ungated':scores=locally
        elif style=='conditional':scores=prior_*locally/base[None,:]*ctx['capable']
        else:scores=prior_*locally/base[None,:]
    if style!='no_omit':scores*=ctx['feasible']
    choice=scores.argmax(-1)
    ask=scores.max(-1)>EPS
    if style=='uniform':
        # Strong information-only control. Query the same globally preferred subject every time.
        choice=prior_.argmax(-1)
        ask=prior_.max(-1)>EPS
    return choice,ask


def query_ids(ctx,col,which):
    keys=[]
    for j in col:
        mode=ctx['programs'][j].get(which,which)
        keys.append(ctx['names'][slot(mode,j)])
    return np.array(keys,int)


def history_rate(ctx,col,readable,signal,method):
    h=ctx['h'];w=ctx['weights']
    code={'proper':'proper','literal':'literal'}.get(method,'joint')
    rate=np.zeros(len(col))
    for j in np.unique(col[readable]):
        take=np.flatnonzero(readable&(col==j))
        weight=w[take]*h['valid'][:,j]
        if method!='unconditional':weight=weight*similarity(signal[take],h['delta'][:,j],1.)
        gain=weight@h[code][:,j]
        rates=RATES[gain.argmax(-1)]
        if method=='labeled':
            label=weight@h['literal'][:,j]
            rates=np.where(label[np.arange(len(take)),gain.argmax(-1)]>=0.,rates,0.)
        if method=='refuse':
            # Full evidence or an exact no-op.
            rates=1.*(gain[:,-1]>0.)
        rate[take]=rates
    return rate


def issue(ctx,plan,how='trained',method='joint'):
    col,ask=plan
    z=ctx['z'];b=ctx['b'];rows=ctx['rows']
    codes=query_ids(ctx,col,how)
    i=np.arange(len(col))
    status=b['status'][i,codes]
    tried=ask&(status!='stop')
    charged=tried&np.isin(status,['search','empty'])
    record=b['access'][i,codes]
    heard=charged&(record>=0)
    ok=heard&(ctx['actual'][i,codes]==col)
    signal=rows['domestic'][record].copy()
    signal[~ok]=0.
    if method=='transfer':ok&=(signal*rows['peers'][record]).sum(-1)>0.
    if method in ('past','paired'):
        prev=priors(z)
        j=b['access'][prev,codes]
        ok&=(prev>=0)&(j>=0)&(ctx['actual'][prev,codes]==col)
        if method=='past':signal=rows['domestic'][j].copy()
    if method=='always':rate=ok.astype(float)
    elif method=='masked':rate=ok*0.
    else:rate=history_rate(ctx,col,ok,signal,method)
    p=condition(z['p'],signal,rate)
    repeat=lambda x:np.broadcast_to(x,z['pred'].shape).copy()
    entry=dict(p=p,pred=posterior(z,p),asked=repeat(tried),request=repeat(np.where(charged,codes,-1)),
               observed=repeat(heard),step=repeat(rate)*np.any(p!=z['p'],axis=-1))
    strict(z,entry)
    return entry


def paired(ctx,plan,actual,method='joint'):
    paid=actual['request'][0]>=0
    candidate=issue(ctx,(plan[0],paid),'exact',method)
    np.testing.assert_array_equal(candidate['request'][0]>=0,paid)
    return candidate


def suite(t,s):
    ctx=build(t,s)
    frozen=result(PARENT,t,s)
    np.testing.assert_array_equal(frozen['ids'],ctx['z']['ids'])
    out={k:pick(frozen,label)for k,label in [('routine','routine'),('prior','agent'),('static_auto','auto')]}
    plans={k:offer(ctx,k)for k in PLANS}
    for k,plan in plans.items():
        how='exact'if k in ('auto','simple','automatic_score','automatic_proper')else 'trained'
        out[k]=issue(ctx,plan,how)
        if k not in EVAL:continue
        for v in COST:
            if v=='topic':continue
            alt=offer(ctx,k,v)
            out[k+'_'+v]=issue(ctx,alt,how)
        for v in WORDS:out[k+'_'+v]=issue(ctx,plan,v)
        for v in DECLINE:
            out[k+'_'+v]=issue(ctx,plan,how,v)
    for k in ('agent','agent_static','agent_uniform','agent_conditional'):
        out[k+'_matched_auto']=paired(ctx,plans['auto'],out[k])
    for mode in ('always','proper','literal','paired','past'):
        out[mode+'_price_matched']=paired(ctx,plans['auto'],out['agent'],mode)
    return out


def config(s):
    return dict(source=sha(mark(PARENT,s)),learning=[sha(receipt(t,s,u))for t in TASKS for u in phases(s)],
          program=sha(Path(__file__)),parents=[sha(Path(v.__file__))for v in (value_practice,value_reroute,
               value_contracts)],actions=list(PLANS),choices=list(WORDS),rates=RATES.tolist(),weight=KERNEL,seed=SEED)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    s=p.parse_args().stage
    freeze(TRIAL,s,config(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)
