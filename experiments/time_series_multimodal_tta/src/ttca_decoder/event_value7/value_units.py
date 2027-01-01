"""Transport a bounded evidence adjustment through the measured reliability of the prior, leaving a zero shift exact."""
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

PLACE=WORK/'transport'
RATIO='ratio'
RETURN='measured'
SAME='unchanged'
FIXED='just_gain'
TREATMENTS=(RATIO,RETURN,FIXED)
EPS=1.e-12


def temperature(p,y):
    # Maximize log likelihood in inverse temperature with a unit log barrier and a unit rate.
    # The regularizer has its mode at 1. No calibration or later outcome is consulted.
    if not len(y)or len(np.unique(y))<2:return 1.
    u=logits(p)
    base=u[np.arange(len(y)),y].sum()
    def change(b):
        return float((softmax(b*u,axis=-1)*u).sum()-base+1.-1./b)
    if change(1.)<=0.:return 1.
    return float(brentq(change,EPS,1.))


def calibrated(p,b):
    if b==1:return p.copy()
    return softmax(logits(p)*b,axis=-1)


def respond(train,y,x,prob,value_,b,mode):
    assert 0.<b<=1.
    if mode==SAME or mode==FIXED:
        change,active=infer(train,y,x,prob,value_)
    elif mode==RETURN or mode==RATIO:
        q=calibrated(train,b);u=calibrated(prob,b)
        change,active=infer(q,y,x,u,value_)
    else:raise ValueError(mode)
    if mode in (RATIO,FIXED):change=change/b
    assert not np.any(change[~active]) and np.all(abs(change)*b<=MAXIMUM+EPSILON)
    return change,active


def example(t):
    z=state(t,TRAIN)
    ref=training_log(t)
    return z,ref,ref['readings'],ref['hits']


def learn(z,ref,x,hits,mode=RATIO):
    times=ref['episodes'];assert np.array_equal(np.arange(len(times)),times)
    p=ref['pre'];y=ref['truth']
    fresh=[]
    for old,ix in partitions(z,times):
        assert z['end'][old].max()<z['times'][ix].min()
        beta=temperature(p[old],y[old])
        delta,active=respond(p[old],y[old],x[old],p[ix],x[ix],beta,mode)
        if delta.shape[1]:gain,net=evaluate(z,ix,delta,y)
        else:gain=net=np.zeros(active.shape)
        fresh.append(dict(idx=ix,scale=np.full(len(ix),beta),delta=delta,active=active,net=net,brier=gain))
    out={k:np.concatenate([v[k]for v in fresh])for k in fresh[0]}
    np.testing.assert_array_equal(out.pop('idx'),ref['example'])
    assert np.all(~out['active']|hits)
    return out|dict(beta=np.asarray(temperature(p,y)))


def make(t):
    z,ref,value_,hits=example(t)
    out={};rows=[]
    for mode in TREATMENTS:
        stats_=learn(z,ref,value_,hits,mode)
        b=float(stats_['beta'])
        result_=stats_['net'].sum(0);gain=stats_['brier'].sum(0)
        rows.append(dict(task=t,mode=mode,beta=b,cap=MAXIMUM/b,n=len(ref['truth']),examples=len(ref['example']),
             support=len(gain),positive=int((gain>EPSILON).sum()),both=int(((gain>EPSILON)&(result_>EPSILON)).sum())))
        out.update({mode+'_'+k:v for k,v in stats_.items()})
    return out,rows


def spec():
    return dict(seed=SEED,seeds=list(SEEDS),source=sha(payoff()),preflight=sha(NOTE),inputs=sha(searched(TRAIN)),
       programs=[sha(Path(m.__file__))for m in (value_actionloss,value_topicviews,value_purchases,value_firmness)],
       code=sha(Path(__file__)),measure=list(TREATMENTS),cap=MAXIMUM)


def receipt():return PLACE/'complete.json'


def build():
    tic=monotonic();f=receipt();cfg=spec()
    if f.exists():
        assert read(f)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    files={};notes=[]
    for t in TASKS:
        flag=f.parent/(t+'.json');q=flag.with_suffix('.npz')
        if not flag.exists():
            tick=monotonic()
            pack,rows=make(t)
            if not q.exists():save_npz(q,**pack)
            else:
                with np.load(q,allow_pickle=False)as old:
                    for k,v in pack.items():np.testing.assert_array_equal(v,old[k])
            publish(flag,dict(spec=cfg,sha=sha(q),rows=rows,utc=utc(),seconds=monotonic()-tick))
        old=read(flag);assert old['spec']==cfg and sha(q)==old['sha']
        files[t]=sha(flag);notes+=old['rows']
        print(t,round(old['rows'][0]['beta'],3),old['rows'][0]['support'],[x['both']for x in old['rows']])
    publish(f,dict(spec=cfg,files=files,table=table(f.with_suffix('.csv'),notes),utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def learned(t):
    f=receipt();flag=f.parent/(t+'.json');q=flag.with_suffix('.npz')
    ref=read(f);d=read(flag)
    assert d['spec']==ref['spec']==spec()and d['sha']==sha(q)and ref['files'][t]==sha(flag)
    with np.load(q,allow_pickle=False)as raw:return dict(raw)


def memory(t,mode):
    ref=training_log(t)
    if mode==SAME:return ref|dict(beta=1.)
    q=learned(t);prefix=mode+'_'
    return ref|{k[len(prefix):]:v for k,v in q.items()if k.startswith(prefix)}


def live(t,s,z,mode=RATIO):
    memo=memory(t,mode);cases,keys,d=returns(t,s)
    assert memo['settled'].max()<z['times'].min()
    p=z['p'].mean(0)
    fresh=measure(d,keys)
    clocks=np.r_[memo['dates'],z['times']]
    pos=clocks.searchsorted(z['times'],'left')-1
    assert np.all(clocks[pos]<z['times'])
    past=np.vstack([memo['readings'],fresh])[pos]
    def changes(x):
        return respond(memo['pre'],memo['truth'],memo['readings'],p,x,float(memo['beta']),mode)[0]
    change=changes(fresh)
    assert not change[~d['hit']].any()
    return dict(cases=cases,keys=keys,memo=memo,evidence=d,moves=change,delayed=changes(past))


if __name__=='__main__':ArgumentParser().parse_args();build()
