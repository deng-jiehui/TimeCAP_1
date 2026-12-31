"""Estimate the value of searching *before* dispatch. Price the new document against interchangeable old evidence."""
from value_last import (OUT,TASKS,SEEDS,SEED,Path,utc,monotonic,np,sha,read,table,publish,digest,ArgumentParser,
      batch,source_free,as_document,posterior,prior,revision,training,brier,condition,lru_cache,receipt,limit,
      before,phases,load,defaultdict,CONTROL)
from value_trials import strict,absent,freeze,review_calibration
from value_check import metrics
from value_data import SPEC
import value_last

ROOT=OUT/'catalogue/purchase'
TEXT=('target','public','history','initial','different')
P=1.e-9
FACTORS=('all','current','error','advantage','unconditional')
SOURCES=('direction','innovation')
START=('regular','first')
ANNOUNCEMENT='forecast update'


@lru_cache(None)
def space(t,stage):
    # Use the earlier vocabulary only, even if a new channel starts offering reports later.
    return tuple([name for name in load(t,'fit') if name!=CONTROL]+['question/'+q for q in TEXT])


def values(z,flows,mask,form='new'):
    fresh,old=flows[:,0],flows[:,1]
    delta={'new':fresh,'old':old,'difference':fresh-old,'mix':(fresh+old)*.5}[form]
    return np.where(mask[:,None],delta,0.)


def act(z,x,weight):
    d=revision(z['p'],x,1.)
    q=condition(z['p'],d,weight)
    return q,posterior(z,q)


@lru_cache(24)
def signals(t,stage,rule):
    sources=space(t,stage)
    items=load(t,stage)
    fresh=[];old=[];news=[]
    for name in sources:
        if name.startswith('question/'):
            obj=as_document(t,stage,name.split('/',1)[1])
            # A one-passage lookup has baseline, current and previous readings computed on that policy.
            a,b=.5*obj['current'],.5*obj['previous']
            if rule=='innovation':
                a=a-.5*obj['baseline']
                b=b-.5*obj['baseline']
            found=obj['observed']
        else:
            r=items[name]
            a,b=r[rule][:,0],r[rule][:,1]
            found=r['active']
        fresh.append(np.where(found[:,None],a,0.))
        old.append(np.where(found[:,None],b,0.))
        news.append(found)
    return dict(new=np.stack(fresh,1),old=np.stack(old,1),active=np.stack(news,1))


def circumstance(z):
    """No article score enters a request. An estimate of the next most competitive class is known before lookup."""
    p=z['p'].mean(0)
    h=(z['off']+z['slope']*z['p']).mean(0)
    h=(h-h.max(1,keepdims=True))/np.maximum(z['slope'].mean((0,2))[:,None],1.e-9)
    s=np.sort(h,axis=-1)
    gap=-s[:,-2]
    decision=h.argmax(-1)
    u=np.column_stack((np.sqrt(p),np.sqrt(np.clip(gap,0.,1.)),.5*np.eye(p.shape[1])[decision]))
    assert np.isfinite(u).all()
    return u


def pay(z,y,g):
    """The same forecaster and the same decision history for both releases and the fallback."""
    p=z['p'].mean(0)
    observed=np.eye(p.shape[1])[y]
    def bill(x):
        step=revision(p,x,1.)
        q=condition(p[:,None],step)
        diff=q-p[:,None]
        profit=np.sum(diff*(observed-p)[:,None],-1)
        risk=.5*np.sum(diff**2,-1)
        return np.stack((profit-risk,profit,risk),axis=-1)
    a,b=bill(g['new']),bill(g['old'])
    # All rows including skipped/empty results contribute, with utility zero for staying put.
    return np.concatenate([a,b],axis=-1)


def portion(z,mask):
    return {k:(v[:,mask] if k in ('p','pred','off','slope')else v[mask]) for k,v in z.items()}


@lru_cache(36)
def earned(t,stage,anchor,rule):
    state=[];returns=[];ids=[];when=[];seen=set()
    for part in phases(stage):
        z=source_free(t,part,anchor)
        # No feedback from a target whose label has not matured yet at the start of this deployment.
        ix=[]
        for i,k in enumerate(z['times']):
            if z['end'][i]>=limit(t,stage) or k in seen:continue
            ix.append(i);seen.add(k)
        assert ix
        sample=portion(z,ix)
        assert sample['end'].max()<limit(t,stage) and part in ('fit','cal')
        y=training(t)[sample['ix']]
        learned={k:v[ix]for k,v in signals(t,part,rule).items()}
        state.append(circumstance(sample))
        returns.append(pay(sample,y,learned))
        ids+=sample['ids'].tolist()
        when+=sample['end'].tolist()
    assert len(ids)==len(set(ids)) and max(when)<limit(t,stage)
    return np.vstack(state),np.vstack(returns),dict(n=len(ids),last=int(max(when)),ids=digest(ids))


def influences(history,now,local):
    n=len(history)
    if not local:return np.ones((len(now),n))/n
    # Proportional hazards of a retrieved result can be very different around a decision boundary.
    d=((now[:,None]-history[None])**2).sum(-1)
    m=min(n-1,int(np.ceil(np.sqrt(n))))
    s=np.maximum(np.partition(d,m,axis=1)[:,[m]],1.e-12)
    v=np.exp(-.5*(d-d.min(1,keepdims=True))/s)
    v=v/v.sum(1,keepdims=True)
    return .5*(v+1./n)


def prices(x,method,default):
    fresh=x[:,:,0]
    previous=x[:,:,3]
    gap=fresh-previous
    advantage=fresh-fresh[:,[default]]
    # Positive value must exceed the previous version and the outside option. No article on the right is live.
    if method=='all':return np.minimum(fresh,gap)
    if method=='current':return gap
    if method=='error' or method=='unconditional':return fresh
    if method=='advantage':return np.minimum(np.minimum(fresh,gap),advantage)
    raise ValueError(method)


def plan(now,hist,payoff,names,method,scope=None):
    weights=influences(hist,now,method!='unconditional')
    x=(weights@payoff.reshape(len(hist),-1)).reshape(len(now),len(names),-1)
    profit=prices(x,method,names.index('question/target'))
    if scope is not None:
        profit[:,[i for i,name in enumerate(names)if name not in scope]]=-np.inf
    winner=np.argmax(profit,axis=1)
    idx=np.arange(len(winner))
    best=profit[idx,winner]
    # A full dose is one unit of observed movement. Fit the shrinkage only on earlier realized outcomes.
    alpha=np.clip(x[idx,winner,1]/np.maximum(2*x[idx,winner,2],P),0.,1.)
    return dict(value=best,asked=np.where(best>P,winner,-1),alternative=winner,alpha=alpha,prices=profit)


def result(z,sig,chosen,scale=1.,policy='new',acceptance=True):
    j=np.broadcast_to(np.asarray(chosen),z['pred'].shape).astype(int)
    real=j.clip(min=0)
    i=np.arange(j.shape[1])
    observed=(j>=0)&sig['active'][i,real]
    x=sig['new'][i,real]
    y=sig['old'][i,real]
    inc={'new':x,'old':y,'difference':x-y,'mix':.5*(x+y),'masked':0.*x}[policy]
    step=np.where(observed&np.any(inc!=0,axis=-1),scale,0.)
    if not acceptance:step=(observed&np.any(inc!=0,axis=-1)).astype(float)
    q,pred=act(z,inc,step)
    result_=dict(p=q,pred=pred,asked=j>=0,request=j,observed=observed,step=step)
    strict(z,result_)
    return result_


def study(t,stage,base,rule):
    z=source_free(t,stage,base)
    now=circumstance(z)
    hist,v,stamp=earned(t,stage,base,rule)
    names=space(t,stage)
    assert hist.shape[0]==stamp['n'] and stamp['last']<z['times'].min()
    suggestions={m:plan(now,hist,v,names,m)for m in FACTORS}
    # Read actual records only after the complete list of pre-search requests has been calculated.
    sig=signals(t,stage,rule)
    return z,names,suggestions,sig,stamp


def contrast(t,stage,base,rule,labels):
    z,names,plans,sig,record=study(t,stage,base,rule)
    scores={}
    i=np.arange(len(z['ids']))
    for tag,params in plans.items():
        j=params['asked']
        choices=np.array(['STOP'if k<0 else names[k]for k in j])
        labels.append(dict(task=t,base=base,reading=rule,label=tag,**record,
                      decisions={k:int(np.sum(choices==k))for k in np.unique(choices)}))
        for k,p in (('new','new'),('old','old'),('news','difference')):
            scores[tag+'_'+k]=result(z,sig,j,policy=p)
        scores[tag+'_estimated']=result(z,sig,j,params['alpha'])
        scores[tag+'_forced']=result(z,sig,params['alternative'])
    for j,k in enumerate(names):
        scores['only/'+k]=result(z,sig,j)
    return z,scores


def screen():
    start=monotonic()
    dest=ROOT/'screen.json'
    cfg=dict(code=sha(Path(__file__)),receipt=[sha(receipt(k))for k in ('fit','cal')],
                 anchors=list(START),readers=list(SOURCES),seeds=list(SEEDS))
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    summary=defaultdict(dict)
    priors={};tasks=[];labels=[]
    for t in TASKS:
        for base in START:
            for mode in SOURCES:
                z,acts=contrast(t,'cal',base,mode,labels)
                y=training(t)[z['ix']]
                def outcomes(item):return metrics(z,y,item['pred'],item['p'])
                vector=lambda r:np.asarray([r[k]for k in ('macro_f1','auroc','brier')])
                priors[t,base]=vector(outcomes(z))
                for q,item in acts.items():
                    outcome=outcomes(item)
                    summary[base,mode,q][t]=vector(outcome)
                    tasks.append(dict(task=t,base=base,reading=mode,method=q,
                          asked=item['asked'][0].sum(),visible=item['observed'][0].sum(),**outcome))
        print(utc(),t,round(monotonic()-start,1))
    grid=[]
    for base in START:
        v=np.mean([priors[t,base]for t in TASKS],0)
        print('anchor',base,*(round(x*100,4)for x in v))
    for (base,mode,q),taken in summary.items():
        scores=np.stack([taken.get(t,priors[t,base])for t in TASKS])
        v=scores.mean(0)
        grid.append(dict(base=base,reading=mode,method=q,f1=v[0],auc=v[1],brier=v[2]))
    grid.sort(key=lambda r:-r['f1'])
    for base in START:
        for mode in SOURCES:
            best=[r for r in grid if r['base']==base and r['reading']==mode]
            print(base,mode,[(r['method'],round(r['f1']*100,3))for r in best if not r['method'].startswith('only/')][:4])
    files={name:table(ROOT/(name+'.csv'),v)for name,v in [('tasks',tasks),('comparison',grid)]}
    publish(dest,dict(spec=cfg,selection=labels,files=files,seconds=monotonic()-start,utc=utc()))


if __name__=='__main__':screen()
