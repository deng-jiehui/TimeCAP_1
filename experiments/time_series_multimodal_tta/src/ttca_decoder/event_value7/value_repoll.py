"""Acquire a phrase shared across multiple releases and verify its cross-environment reliability.
This is the language-free statistical competitor, not an agent result.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_partition import (FOLDER,DESCRIPTOR,MEASURE,BULLETIN,CONTRACT,CALENDAR,
   AXES,SMOOTH,EPS,CAP,MEAN,MARGINAL,MINIMUM,matrix,partitions,proportions,move,
   load,mark as indexed,signal,fit)
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_data import fixed
from value_casebook import CONTRACT as RULES,frequency
from value_assimilate import limit
import re,value_partition,value_seek,value_casebook
from value_sensors import PORT
from value_earmarks import labels
from value_inspection import assess
from value_backcast import delivery
from value_stipulate import TRIAL as STRONG
from value_rebuttal import TRIAL as CHALLENGE
from value_witnesses import trends
from scipy.special import expit,logit
import value_earmarks,value_inspection,value_witnesses

from value_replicates import (HOME,OVERALL,PARALLEL,DURATION,LEVELS,TEXTS,MIN_COVERAGE,
        MIN_REPLICATES,REGULAR,FLOOR,EVAL,HOLD,CUTOFF,structure,pool,signal_ as math_,
        stamp as origin,material)
from value_swap import base
from value_conditions import value
import value_replicates,value_conditions

TRIAL='repoll'
PRIMARY='cross'
DEPENDENT='shared'
ROOT=HOME/'payments'
INTERVALS=16
START='routine'
REFERENCE='calendar'
ARM='confirmed'
LITERAL='statistical'
PREVIEW='decision'
GATE='consensus'
FOCUS='across'
GAIN='joint'
THRESH=1.e-10
TESTS=(PRIMARY,DEPENDENT,'time','naive','median','last','first','peak')
INCUMBENTS={'routine':(STRONG,'routine'),'calendar':(STRONG,'calendar'),
            'global':(STRONG,'global'),'strict':(STRONG,'global_strict'),
            'rebuttal':(CHALLENGE,'agent'),'delay_control':(CHALLENGE,'past')}


def benchmark(t,s,v):
    if v in (START,REFERENCE):return base(t,s,v)
    method,key=INCUMBENTS[v]
    item=pick(result(method,t,s),key)
    return state(t,s)|dict(p=item['p'],pred=item['pred'])


def merit(t,s,space,method=PRIMARY,scope=DEPENDENT,objective=GAIN,expense=False):
    meta,d=material(t,s,space)
    aligned=(np.sign(d['by_test'])==np.sign(d['test'])).all(0)
    legal=(d['by_n'].min(0)>=MIN_COVERAGE)[:,None]
    real=d['held_brier'];info=d['held_likelihood']
    ok=(real>0.)&(info>0.)&aligned&legal
    names=np.array([r['group']for r in meta])
    cost=np.array([r['bill']for r in meta])[:,None]
    if scope==DEPENDENT:ok&=np.array([len(r['issuers'])>=2 for r in meta])[:,None]
    elif scope!='any':ok&=(scope==names)[:,None]
    credit=np.maximum(info,0.)/(1.+np.sqrt(d['held_variance']))
    hard=d['held_fix']-d['held_harm'];weight=np.sqrt(1.+d['held_fix']+d['held_harm'])
    if objective=='joint':credit*=np.maximum(hard,0.)/weight
    elif objective=='safe':ok&=(hard>=0)
    elif objective=='hard':credit=np.maximum(hard,0.)/weight
    elif objective=='brier':credit=np.maximum(real,0.)/(1.+np.sqrt(d['held_brier_var']))
    elif objective!='soft':raise KeyError(objective)
    if method==PRIMARY:
        ok&=d['same']>=MIN_REPLICATES
        right=d['between']
    elif method==DEPENDENT:right=d['within']
    elif method=='time':right=d['across']
    elif method=='median':right=d['median']
    elif method=='last':right=abs(d['by_test'][-1])
    elif method=='first':right=abs(d['by_test'][0])
    elif method=='peak':right=d['lead']
    elif method=='naive':right=np.ones_like(credit)
    else:raise KeyError(method)
    return np.where(ok,np.maximum(0.,right)*credit,0.)/(np.sqrt(cost)if expense else 1.)


def pick_items(score,parts='all',mode='top'):
    indexes=range(score.shape[1])
    actions=[]
    for a in indexes:
        candidates=np.flatnonzero(score[:,a]>THRESH)
        if not len(candidates):continue
        if parts=='binary'and a!=0:continue
        ix=candidates[np.argsort(-score[candidates,a],kind='stable')]
        actions.append((a,int(ix[0])))
    if not actions:return ()
    if mode=='winner':
        return (max(actions,key=lambda item:score[item[1],item[0]]),)
    return tuple(actions)


@lru_cache(4096)
def impact(t,s,space,a,j,prior):
    meta,d=material(t,s,space);z=benchmark(t,s,prior)
    m=len(d['history'])
    ok=d['count'][:m,j]>=MIN_REPLICATES
    x=d['now'][:m,j][ok]*d['gain'][j,a]
    assert len(x)>=MIN_COVERAGE
    probes=np.quantile(x,(np.arange(INTERVALS)+.5)/INTERVALS)
    u=np.mean([value(z,a,r)for r in probes],0)*ok.mean()
    q,p=proportions(z['p'])
    soft=(p[:,:,a]*q[:,:,a]*(1.-q[:,:,a])).mean(0)
    return u,soft


def order(t,s,prior=START,space=MEAN,actions=None,method=PRIMARY,scope=DEPENDENT,objective=GAIN,
           expense=False,timing=PREVIEW,mode='top'):
    merit_=merit(t,s,space,method,scope,objective,expense)
    menu=actions if actions is not None else pick_items(merit_,mode=mode)
    b=benchmark(t,s,prior)
    n=len(b['ids'])
    if not len(menu):return dict(axis=np.full(n,-1),question=np.full(n,-1))
    offers=[]
    for a,j in menu:
        u,p=impact(t,s,space,a,j,prior)
        w={'decision':u,'always':np.ones(n),'soft':p}[timing]
        offers.append(w*merit_[j,a])
    offers=np.stack(offers,1);v=offers.max(1)
    query=np.asarray(menu)[offers.argmax(1)]
    return dict(axis=np.where(v>THRESH,query[:,0],-1),question=np.where(v>THRESH,query[:,1],-1))


def access(t,s,plan,prior=START,space=MEAN,answer='fresh',gate=GATE,power=1.):
    z=benchmark(t,s,prior)
    a=plan['axis'];j=plan['question'];live=j>=0
    if not live.any():return absent(z)
    m,d=material(t,s,space)
    n=len(d['history']);i=np.arange(len(j));r=i+n
    seen=live&(d['count'][r,j]>=MIN_REPLICATES)
    x=d['now'][r,j];coef=d['gain'][j,a]
    agree=abs(d['sign'][r,j])==d['count'][r,j]
    if answer=='past':
        x=d['old'][i,j];seen=live&(d['was'][i,j]>=MIN_REPLICATES)
        # The historical control may not condition on the current observation.
        assert gate=='any'
    elif answer=='single':
        js=d['representative'][j,a]
        f=load(t,s)[1]
        x=f[space][r,js];coef=f[space+'_gain'][js,a]
        seen=live&f['visible'][r,js]
        assert gate=='any'
    elif answer=='hidden':x=x*0.
    elif answer=='reverse':x=-x
    else:assert answer=='fresh'
    if gate=='any':use=seen
    elif gate=='consensus':use=seen&agree
    elif gate=='split':use=seen&~agree
    elif gate=='majority':use=seen&(d['sign'][r,j]*x>0.)
    else:raise ValueError(gate)
    p=move(z['p'],a[None,:],np.where(use,x*coef*power,0.)[None])
    def expand(v):return np.broadcast_to(v,z['pred'].shape).copy()
    ix=np.where(live,a*len(m)+j,-1)
    result_=dict(p=p,pred=posterior(z,p),asked=expand(live),observed=expand(seen),request=expand(ix),
        step=np.max(abs(p-z['p']),axis=-1))
    strict(z,result_)
    return result_


def design():
    yield ARM,{}
    for name in TESTS:
        if name!=PRIMARY:yield name,dict(method=name)
    for name in ('soft','brier','safe','hard'):yield 'credit_'+name,dict(objective=name)
    for name in ('always','soft'):yield 'search_'+name,dict(timing=name)
    for name,v in [('bound','any'),('source',DURATION),('window',PARALLEL),('united',OVERALL)]:
        yield name,dict(scope=v)
    for name in ('single','past','reverse','hidden'):
        yield name,dict(lock=ARM,answer=name,gate='any')
    for k in ('majority','split','any'):yield k,dict(lock=ARM,gate=k)
    yield 'rank',dict(space=MARGINAL)
    yield 'discount',dict(expense=True)
    yield 'winner',dict(mode='winner')
    yield 'damped',dict(lock=ARM,power=.5)
    for a in ('calendar','strict'):
        yield 'add_'+a,dict(prior=a)
        yield 'add_'+a+'_all',dict(prior=a,gate='any')


def suite(t,s):
    out={k:pick(result(name,t,s),v)for k,(name,v)in INCUMBENTS.items()}
    if t not in informative():return out|{k:out[START]for k,_ in design()}
    plans={}
    for name,kwargs in design():
        prior=kwargs.pop('prior',START);space=kwargs.pop('space',MEAN)
        parent=kwargs.pop('lock',None)
        body={k:kwargs.pop(k)for k in ('gate','power','answer')if k in kwargs}
        action=plans[parent]if parent else order(t,s,prior,space,**kwargs)
        plans[name]=action
        out[name]=access(t,s,action,prior,space,**body)
    for k in ('p','pred'):np.testing.assert_equal(out['hidden'][k],out[START][k])
    return out


def settings(s):
    return dict(stage=s,script=sha(Path(__file__)),source=sha(origin(s)),seed=SEED,seeds=list(SEEDS),
        controls={k:sha(snapshot(name,s))for k,(name,v)in INCUMBENTS.items()},
        specifications=[[n,v]for n,v in design()],modules=[sha(Path(m.__file__))for m in
                                (value_partition,value_replicates,value_conditions)])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=CUTOFF);s=p.parse_args().stage
    freeze(TRIAL,s,settings(s),suite,False)
    if s==HOLD:review_calibration(TRIAL)
