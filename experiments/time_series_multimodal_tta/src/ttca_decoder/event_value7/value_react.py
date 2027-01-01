"""A matched source of probability change and a calibrated-prior control on all assigned samples."""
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
from value_firmness import WORK,PRIMARY,INCUMBENT,PRIOR,origin,box,NOTE
from value_topicviews import load as returns,mark as searched,CROWD,DESK,DIGITS,PLAIN,HEADER_ONLY
from value_actionloss import measure,partitions,apply as as_is
from value_purchases import (weights,value,plans,act,schedule,post_value,RAW,WRITTEN,BETTER,
     DYNAMIC,POST,FREE,AUTO,SEPARATE,COLD,SHUFFLED,ENOUGH,paired)
from value_purchasestudy import (proposals_,check_controls,FEE,ROLE)
from scipy.optimize import brentq
import value_actionloss,value_topicviews,value_purchases,value_purchasestudy,value_firmness
from value_units import (PLACE,RATIO,RETURN,SAME,FIXED,TREATMENTS,temperature,calibrated,respond,learn,
      receipt as paid,live,memory)
from value_reachability import possible as changeable
import value_units,value_reachability

TRIAL='react'
LOG=PLACE/'decisions'
COMPACT='short'
AVAILABLE='service'
DESIGNS=(ROLE,'auto_full',FEE,'auto_dates','raw','rewritten','literal_control','writer_control',
          'unlearned','reuse','no_search','commit','always','joint','permuted','workshop','old')


def possible(z,memo,mode):
    x=memo['readings']
    n=len(z['times']);p=z['p'].mean(0)
    if not x.shape[1]:return np.zeros((n,0),bool)
    ends=[np.full((n,x.shape[1]),sign*np.finfo(float).max)for sign in (-1.,1.)]
    opts=[respond(memo['pre'],memo['truth'],x,p,e,float(memo['beta']),mode)[0]for e in ends]
    return changeable(z,*opts)


def compact(pos,plan):
    a,i,c=plan
    if not pos.shape[1]:
        assert np.all(a<0)
        return plan
    keep=(a>=0)&pos[np.arange(len(a)),a]
    return np.where(keep,a,-1),i,c


def selections(h,z,mode):
    memory={k:h[k]for k in ('cases','keys','memo')}
    meta=plans(memory,z)
    candidates=list(proposals_(memory,meta))
    check_controls(candidates,memory)
    viable=possible(z,memory['memo'],mode)
    names={};details={}
    for name,query,kw in candidates:
        if name not in DESIGNS:continue
        if name in ('reuse','no_search'):kw['anchor']=details[ROLE]['adopt']
        item,trace=act(z,h,meta,query,**kw)
        names[name]=item;details[name]=trace
        if name in (ROLE,'auto_full'):
            reduced=compact(viable,query)
            out,extra=act(z,h,meta,reduced,**kw)
            np.testing.assert_array_equal(out['pred'],item['pred'])
            names[name+'_'+COMPACT]=out;details[name+'_'+COMPACT]=extra
    np.testing.assert_array_equal(names['no_search']['p'],z['p'])
    return names,details


def setup(s):
    return dict(seed=SEED,seeds=list(SEEDS),code=sha(Path(__file__)),stage=s,price=sha(paid()),
          baseline=sha(snapshot(AUTOMATIC,s)),original=sha(snapshot(OLDER,s)),proof=sha(searched(s)),
          algorithms=[sha(Path(m.__file__))for m in (value_units,value_purchasestudy,value_reachability)],
          views=list(DESIGNS),controls=list(TREATMENTS))


def remember(t,s,notes):
    j=LOG/s/(t+'.json');q=j.with_suffix('.npz')
    work={k:np.stack([v[k]for v in notes.values()])for k in next(iter(notes.values()))}
    if not q.exists():save_npz(q,**work)
    else:
        with np.load(q,allow_pickle=False)as d:
            for k,v in work.items():np.testing.assert_array_equal(d[k],v)
    mark_=dict(spec=setup(s),order=list(notes),sha=sha(q))
    if j.exists():assert read(j)==mark_
    else:publish(j,mark_)


def neutral(z,beta):
    p=calibrated(z['p'],beta)
    return absent(z|dict(p=p,pred=posterior(z,p)))


def suite(t,s):
    base=origin(t,s,PRIMARY)
    all_={v:absent(origin(t,s,v))for v in (PRIOR,PRIMARY)}
    all_['old']=pick(result(OLDER,t,s),'strict_agent')
    log={};learning=None
    for mode,who in [(RATIO,PRIMARY),(RETURN,PRIMARY),(FIXED,PRIMARY),(RATIO,PRIOR)]:
        z=base if who==PRIMARY else origin(t,s,who)
        h=live(t,s,z,mode)
        row,detail=selections(h,z,mode)
        prefix=(mode if who==PRIMARY else 'routine')+'_'
        for k,p in row.items():
            assert prefix+k not in all_
            all_[prefix+k]=p;log[prefix+k]=detail[k]
        if mode==RATIO:
            all_[prefix+'only_temperature']=neutral(z,float(h['memo']['beta']))
        if who==PRIMARY and mode==RATIO:learning=detail[ROLE]
        if who==PRIMARY:
            # Keep all search decisions and all accept/reject gates. Measure the effect on an identical invoice.
            q=learning['action'],learning['topic'],learning['gain']
            fixed,trace=act(z,h,plans(h,z),q,anchor=learning['adopt'])
            np.testing.assert_array_equal(trace['cost'],learning['cost'])
            all_['pinned_'+mode]=fixed
    h=as_is(t,s,base)
    all_['pinned_original']=act(base,h,plans(h,base),q,anchor=learning['adopt'])[0]
    np.testing.assert_array_equal(all_['pinned_ratio']['p'],all_['ratio_agent']['p'])
    for a in ('pinned_original','pinned_measured','pinned_just_gain'):
        for k in ('request','observed'):
            np.testing.assert_array_equal(all_[a][k],all_['pinned_ratio'][k])
    remember(t,s,log)
    return all_


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    s=p.parse_args().stage
    freeze(TRIAL,s,setup(s),suite,False)
    if s==CLOSE:review_calibration(TRIAL)
