"""Two independent historical decisions: buy an answer, then act on the evidence or revert exactly."""
from value_rehearse import (state,current,move,role,practices,training,limit,report,ATTR,PHASES,MIX,
      ROOT,TASKS,SPEC,SEED,SEEDS,READINGS,read,sha,digest,Path,np,Counter,monotonic,publish,utc,table,
      ArgumentParser,lru_cache,posterior,payload,flag)
from value_skills import CODES,ALERT,TERM
from value_manual import compare,stamp
from value_trials import freeze,review_calibration,absent,strict,pick,result,mark
import value_manual,value_rehearse,value_skills

NAME='permit'
CHANGES=set(CODES)|{ALERT}
PAST=set(CODES[:-1])
CONTROL=('economic','automatic','target','history')
ARMS=(*CONTROL,*ATTR)
MODES=('strong','safe','plain','combined')


def chosen(x,y):
    return np.where(x>=0,y[np.arange(len(x)),x],-np.inf)


def rank(t,s,rule,mask):
    profile=practices(t,s)
    table_=np.array([[v['prices'][rule]['direction']for v in w['readers']]for w in profile['plans']])
    if rule=='combined':table_*=.5
    active=[w['known']and w['key'][0]not in mask for w in profile['plans']]
    table_[~np.array(active)]=0.
    best=table_.sum(2).argmax(1)
    permission=table_[np.arange(len(best)),best]
    return best,permission,np.array(active)


def purchase(sim,names,permission,mode,active):
    valid=active[None,:]&np.isfinite(sim)
    price=permission.sum(1)
    # All pre-search priorities and all refusals here are independent of the current response.
    if mode=='economic':cost=np.broadcast_to(price,sim.shape)
    elif mode=='automatic':cost=np.maximum(sim,0.)*price[None,:]
    else:cost=sim
    cost=np.where(valid,cost,-np.inf)
    planned=np.where(valid.any(1),cost.argmax(1),-1)
    ask=(planned>=0)&(price[planned]>0.)
    return planned,ask


def plan(t,s,mode,rule='strong',mask=frozenset()):
    book=compare(t,s)
    base='target'if mode in ('automatic','economic')else mode
    v=book[base]
    which,directions,active=rank(t,s,rule,mask)
    planned,ask=purchase(v['score'],v['index'],directions,mode,active)
    return dict(action=planned,ask=ask,direction=directions,read=which,mode=mode)


def select(z,rows,chosen_,force=None,post=True,hide=False,reader=None):
    request=chosen_['action']
    allowed=chosen_['ask']if force is None else force
    issue=np.where(allowed,request,-1)
    n=len(issue);pos=np.arange(n)
    a=chosen_['read'][issue] if reader is None else np.full(n,reader)
    d=rows['effect'][issue,:,a,pos].mean(1)
    valid=(issue>=0)&rows['reports'][issue,pos]
    d[~valid]=0.
    sign=role(z,d)
    authorize=chosen_['direction'][issue,(sign>0).astype(int)]>0.
    if post:d[~authorize|(sign==0)]=0.
    if hide:d[:]=0.
    q=move(z['p'],d)
    def copy(x):return np.broadcast_to(x,z['pred'].shape).copy()
    out=dict(p=q,pred=posterior(z,q),asked=copy(request>=0),request=copy(issue),
          observed=copy(valid),step=copy(MIX*np.any(d!=0.,axis=1)))
    strict(z,out)
    return out


def suite(t,s):
    z=state(t,s);r=payload(t,s)
    out={'routine':absent(z)}
    plans={mode:plan(t,s,mode)for mode in ARMS}
    for mode,p in plans.items():out[mode]=select(z,r,p)
    p=plans['lesson'];ask=p['ask']
    for k in ('automatic','economic','target','history','catalogue','open','scrambled'):
        out[k+'_matched']=select(z,r,plans[k],force=ask)
    out['all_queries']=select(z,r,p,force=p['action']>=0)
    out['all_answers']=select(z,r,p,post=False)
    out['masked']=select(z,r,p,hide=True)
    out['restore']=select(z,r,p,post=False,reader=0)
    for k,policy in (('legacy',CHANGES),('original',PAST)):
        for m in ['lesson','automatic','economic']:
            alt=plan(t,s,m,mask=policy)
            out[k+'_'+m]=select(z,r,alt)
    for rule in MODES[1:]:
        for mode in ('lesson','automatic','economic'):
            alt=plan(t,s,mode,rule)
            out[rule+'_'+mode]=select(z,r,alt)
    return out


def source(s):
    return dict(stage=s,queries=sha(stamp(s)),feedback=sha(report(s)),answers=sha(flag(s)),
           programs=[sha(Path(m.__file__))for m in (value_manual,value_rehearse,value_skills)]+[sha(Path(__file__))],
           versions=list(MODES),seed=SEED,steps=MIX,actions=1)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PHASES)
    s=p.parse_args().stage
    freeze(NAME,s,source(s),suite,restrict=False)
    if s=='cal':review_calibration(NAME)
