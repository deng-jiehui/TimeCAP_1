"""Ablate adaptive questions, ranking and use of the answer, with exact abstention and paired decisions."""
from value_prospect import (RULES,DEVELOP,TOL,MIN,SEEDS,SEED,AREA,published,history,eligible,earn,mark as model,
    file,config,role,moved,movement,posterior,np,Path,sha,ArgumentParser,read,utc,table,publish)
from value_branchquery import similarities,spec,header,TYPES,AUTO
from value_trials import strict,freeze,absent,review_calibration,result,pick,mark
from value_skills import BOUND
import value_branchquery,value_prospect

TRIAL='revelation'


def reach(z):
    # If even a maximal pairwise odds multiplier leaves the original winner invulnerable, don't query.
    p=z['p'];cap=np.exp(BOUND)
    v=z['off'];w=z['slope']
    assert np.min(w)>=-1.e-9
    upper=v+w*cap*p/(1.-p+cap*p)
    lower=v+w*p/(p+(1.-p)*cap)
    pred=z['pred']
    hi=np.where(np.eye(p.shape[-1])[pred]>0.,-np.inf,upper)
    lo=np.take_along_axis(lower,pred[...,None],axis=-1)[...,0]
    return np.any(np.max(hi,axis=-1)>=lo,axis=0)


def candidate(t,s,selector='earlier',rule='sqrt',method='joint',active='value',all_tasks=False):
    z,r=published(t,s)
    learned=earn(t,s,method,rule)
    mode='target'if selector in ('expected','exposure','statistical','potential')else selector
    texts=similarities(t,s)[mode]
    v=texts['score'];valid=np.isfinite(v).any(1)
    opportunity=r['option'].mean(0)
    risk=r['dispersion'].sum(-1).mean(0)
    costs=learned[:,0]
    if active=='signed':costs=learned[:,1:].sum(1)
    if active=='free':costs=np.ones_like(costs)
    if selector=='expected':q=opportunity
    elif selector=='exposure':q=risk
    elif selector=='statistical':q=np.ones_like(v)
    elif selector=='potential':q=r['count'].mean(0)
    else:q=np.maximum(v,0.)*np.where(valid,np.maximum(opportunity.max(1),TOL),0.)[:,None]*(
                 .5+np.divide(opportunity,np.maximum(opportunity.mean(1,keepdims=True),TOL)))
    if active=='literal':
        # No reordering by search value. Only check the returned topic's known value before committing.
        j=texts['index']
        issued=valid&(costs[j]>0.)
    else:
        scores=q*costs[None,:]
        j=np.where(valid,scores.argmax(1),-1)
        issued=valid&(scores.max(1)>0.)
    require=(t in eligible())or all_tasks
    take=issued&reach(z)&require
    return dict(j=j,request=take,recommended=issued&require,method=selector,
                direction=learned[:,1:],signed=(active=='signed'),rule=rule)


def issue(z,r,plan,force=None,read=True,scale=None,skip=False):
    ask=plan['j']>=0
    choice=plan['request'] if force is None else force
    ix=np.where(ask&choice,plan['j'],-1)
    i=np.arange(len(ix))
    observed=(ix>=0)&r['available'][i,ix]
    change=movement(r['base'],r['opened'][:,i,ix],r['count'][:,i,ix],scale or plan['rule'])
    change[:,~observed]=0.
    if not read:change[:]=0.
    if plan['signed']and not skip:
        sign=role(z,change.mean(0))
        permit=plan['direction'][ix,(sign>0).astype(int)]>0.
        change[:,~permit|(sign==0)]=0.
    q=moved(z['p'],change)
    def rep(a):return np.broadcast_to(a,z['pred'].shape).copy()
    out=dict(p=q,pred=posterior(z,q),request=rep(ix),asked=rep(ask),observed=rep(observed),
             step=np.max(np.abs(q-z['p']),axis=-1))
    strict(z,out)
    return out


def audit_source(t,s,plans,r):
    ledger=[]
    for tag,p in plans.items():
        j=p['j'];issued=p['request'];valid=p['recommended']
        for pos,key in enumerate(r['keys']):
            if not np.any(j==pos):continue
            ledger.append(dict(task=t,arm=tag,index=pos,subject=key[-1],planned=int((j==pos).sum()),
                 has_value=int((valid&(j==pos)).sum()),issued=int((issued&(j==pos)).sum())))
    name=AREA/s/'billing'/(t+'.csv')
    if not name.exists()and ledger:table(name,ledger)


def suite(t,s):
    z,r=published(t,s)
    out={'routine':absent(z)}
    def ask(*args,**kw):return candidate(t,s,*args,**kw)
    plans={k:ask(k)for k in ('expected','exposure','statistical','potential',*AUTO,*TYPES)}
    plans.update({'signed':ask(active='signed'),'signed_auto':ask('expected',active='signed'),
          'literal':ask(active='literal'),'untrained':ask(active='free'),
          'untrained_auto':ask('expected',active='free')})
    p=plans['earlier'];budget=p['request']
    audit_source(t,s,plans,r)
    for name,q in plans.items():out[name]=issue(z,r,q)
    for mode in ('expected','statistical','target','history','broad','list','random'):
        out[mode+'_matched']=issue(z,r,plans[mode],force=budget)
    out['hidden']=issue(z,r,p,read=False)
    out['no_keep']=issue(z,r,plans['signed'],skip=True)
    out['no_margin']=issue(z,r,p,force=p['recommended'])
    for key in ('raw','count'):
        out[key]=issue(z,r,p,scale=key)
        out[key+'_learned']=issue(z,r,ask(rule=key))
        out[key+'_auto']=issue(z,r,ask('expected',rule=key))
    for key in ('economic','classification'):
        out[key]=issue(z,r,ask(method=key))
        out[key+'_auto']=issue(z,r,ask('expected',method=key))
    for name in ('expected','exposure','earlier','history'):
        q=ask(name,active='free',all_tasks=True)
        out[name+'_unguarded']=issue(z,r,q)
    return out


def setup(s):
    return dict(policy=sha(Path(__file__)),programs=[sha(Path(v.__file__))for v in (value_prospect,value_branchquery)],
           source=sha(model(s)),pricing=sha(file(s)),prior=config(s),writer=spec(s),index=sha(header(s)),
           seed=SEED,seeds=list(SEEDS),step='sqrt',cap=BOUND,budget=1)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEVELOP)
    a=p.parse_args()
    freeze(TRIAL,a.stage,setup(a.stage),suite,restrict=False)
    if a.stage=='cal':review_calibration(TRIAL)
