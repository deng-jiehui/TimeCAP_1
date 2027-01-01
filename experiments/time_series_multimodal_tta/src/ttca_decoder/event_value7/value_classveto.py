"""Reconsider a proposed label change using only earlier, settled outcomes of similar answers.

The original candidates, documents, costs and decision function are fixed. The critic can
only keep the original intervention or decline it for all three training seeds.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_last import receipt as records
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_partition import (load as terms,mark as inventory,inventory as sources,brief)
from value_purchasestudy import TRIAL as OLDER
from value_stipulate import TRIAL as AUTOMATIC
from value_skills import logits
from scipy.special import softmax
from itertools import product,chain
import value_assimilate,value_trials,value_last,value_partition,value_repoll,value_backcast
from value_actionloss import apply as current,returns,measure
from value_topicviews import (CROWD,DESK,DIGITS,PLAIN,HEADER_ONLY,FIND,ISSUE,ALL,
     mark as searched,load as topics,press,open_terms,USUAL)
from value_purchases import (KERNEL,ENOUGH,EQUALIZATION,weights,paired,post_value,
    plans as priced,act,schedule as policy,historical_age,AUTO,DYNAMIC,RAW,WRITTEN,COLD,FREE)
from value_releaseunit import share
from value_firmness import origin,PRIMARY,PRIOR
from value_offerdesk import best,match
from value_invoice import TRIAL as BILL
import value_actionloss,value_purchases,value_topicviews,value_releaseunit,value_invoice
from value_classvalue import (RECORDS,RIDGE,SMALL,NEVER,GATE,SOFT,FREEFORM,ALL_RULES,PER,response,
      settled,take,frequency,prior_variance,estimate,authorize,advantage,forecast,apply as anticipate,
      before as plan)
from value_gatesample import TRIAL as COMPRESSED
from value_exposure import DIRECT,CELLS
import value_classvalue,value_exposure

CHECK=RECORDS/'practice.json'
SUPPORT='support'
CONTRARY='contrary'
AGREE='consistent'
REVENUE='profitable'
ORIGINAL='original'
STRATEGIES=(ORIGINAL,SUPPORT,CONTRARY,AGREE,REVENUE)
LEVELS={SUPPORT:FREEFORM,CONTRARY:FREEFORM,AGREE:SOFT,REVENUE:GATE}


def compare(z,item,q):
    n=len(z['ix'])
    prior=z['p']
    act=item['request'][0]
    for a in item['request']:np.testing.assert_array_equal(act,a)
    changed=(z['pred']!=item['pred']).any(0)
    if not changed.any():
        return {name:np.ones(n,bool)for name in STRATEGIES}
    # Only the direction of an actual accepted update can trigger reconsideration.
    step=np.log(item['p'].clip(min=1.e-20))-np.log(np.maximum(prior,1.e-8))
    step-=step.mean(-1,keepdims=True)
    idx=step.mean(0).argmax(-1)
    assert (act[changed]>=0).all()
    serial=np.arange(n)
    d=q['logit'][serial,act,idx]
    p=softmax(np.log(prior.clip(min=1.e-20))+d[None],axis=-1)
    v=z['off']+p*z['slope']
    utility=lambda a:np.take_along_axis(v,a[:,:,None],axis=2)[:,:,0]
    gain=(utility(item['pred'])-utility(z['pred'])).mean(0)
    checks={ORIGINAL:np.ones(n,bool)}
    for name,rule in LEVELS.items():
        qualified=authorize(q,rule)[serial,act,idx]
        if name==CONTRARY:approval=~qualified|(gain>=-SMALL)
        else:approval=qualified&(gain>SMALL)
        checks[name]=~changed|approval
    return checks


def censor(z,a,ok):
    assert len(ok)==a['p'].shape[1] and ok.dtype==bool
    result_=dict(a,p=np.where(ok[None,:,None],a['p'],z['p']),
        pred=np.where(ok[None],a['pred'],z['pred']),step=np.where(ok[None],a['step'],0.))
    strict(z,result_)
    np.testing.assert_array_equal(result_['observed'],a['observed'])
    return result_


def historical(z,h,cases,keys,old,ids):
    raw=take(h,old)
    memo=dict(delta=raw['raw'],brier=raw['g'],net=raw['net'],hits=raw['present'],
         active=raw['active'],prob=raw['p'])
    portion=take(h,ids)
    need=dict(memo=memo,keys=keys,cases=cases,moves=portion['raw'],
              evidence=dict(hit=portion['present'],bill=portion['bill']))
    meta=priced(need,z)
    choice=policy(need,meta)
    auto=policy(need,meta,policy=AUTO)
    return {k:act(z,need,meta,r)[0] for k,r in (('topics',choice),('auto',auto))}


def trace(z,out,y,ok):
    k=z['p'].shape[-1]
    correct=vote(z['pred'],k)==y;after=vote(out['pred'],k)==y
    loss=.5*((np.eye(k)[y]-z['p'])**2-(np.eye(k)[y]-out['p'])**2).sum(-1).mean(0)
    net=(out['pred']==y).astype(float)-(z['pred']==y).astype(float)
    return dict(n=len(y),asked=int(out['asked'][0].sum()),
           stopped=int((~ok).sum()),swapped=int(np.any(out['pred']!=z['pred'],axis=0).sum()),
           repairs=int((after&~correct).sum()),damage=int((correct&~after).sum()),
           net=float(net.mean(0).sum()),gain=float(loss.sum()))


def screen(t):
    h,cases,keys=settled(t);x=state(t,TRAIN)
    if not keys:return
    for start in range(ENOUGH,len(h['p']),PER):
        old=np.flatnonzero(h['end']<h['clock'][start])
        ids=np.arange(start,min(start+PER,len(h['p'])))
        selected=h['examples'][ids]
        z={k:x[k][:,selected]for k in ('p','pred','off','slope')}
        z.update(ix=x['ix'][selected],times=x['times'][selected])
        q=plan(t,z,take(h,old))
        forecasts=historical(z,h,cases,keys,old,ids)
        for role,item in forecasts.items():
            for name,ok in compare(z,item,q).items():
                r=censor(z,item,ok)
                yield dict(task=t,role=role,method=name,start=int(h['clock'][start]),through=int(h['end'][old].max()),
                        **trace(z,r,h['y'][ids],ok))


def setup():
    return dict(code=sha(Path(__file__)),fit=sha(payoff()),base=sha(STAMP),seed=SEED,seeds=list(SEEDS),
            software=[sha(Path(x.__file__))for x in (value_classvalue,value_purchases,value_assimilate,
                     value_actionloss,value_releaseunit,value_backcast)])


def practice():
    tic=monotonic();cfg=setup()
    if CHECK.exists():
        assert read(CHECK)['spec']==cfg and sha(CHECK.with_suffix('.csv'))==read(CHECK)['trace']
        return
    rows=[r for t in TASKS for r in screen(t)]
    assert all(r['through']<r['start']for r in rows)
    for role in ('topics','auto'):
        for name in STRATEGIES:
            b=[r for r in rows if r['method']==name and r['role']==role]
            print(role,name,*(round(sum(r[k]for r in b),4)for k in ('n','asked','stopped','swapped','repairs','damage','net','gain')))
    publish(CHECK,dict(spec=cfg,trace=table(CHECK.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    ArgumentParser().parse_args()
    practice()
