"""Exact additive decomposition of old F1 differences by actual exposure, not by the query string.

Evaluate both orders of replacing records. A changed-return effect can still mix retrieval and
interpretation. A same-return effect cannot be attributed to retrieving a different item.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,CACHE)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_purchasestudy import TRIAL as STUDY
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin
from value_invoice import TRIAL as PAIR,ROOTPAY,TESTS,FACTOR,STRONG
from value_topicviews import (ALL,USUAL,DESK,CROWD,DIGITS,PLAIN,load as topics,mark as searched,press,
                panel,stemming,match,open_terms)
from value_streamtext import verify as word_index,MARK as INDEX
from value_speechbank import articles,SIGN as RELEASES,signature
from value_forumposts import connection
from value_skills import logits
from scipy.special import softmax
from itertools import combinations,chain,product
from hashlib import sha256
import csv,re,json
import value_assimilate,value_trials,value_invoice,value_topicviews,value_streamtext,value_actionloss
from value_exposure import (profile,identify,context,action,EQUAL,DIRECT,CELLS,LOCK as WITNESSES)
from value_leadjudge import (Model,REVISION,SYSTEM,LIMIT,flock,LOCK_EX,LOCK_NB,hardware,ExitStack,MODEL_CACHE)
import value_exposure,value_leadjudge
from datetime import datetime,timezone
from value_samecopy import (ROOT,WIDTH,load as archive,manifest,signed,survey,ANGLE,TEXT,EMBARGO,FIT)
from value_pairs import align,reference as interval,save_summary,REPS,BLOCKS,time_blocks,evaluator,CLOCK
from value_data import matrices
from value_factorials import comparisons
import value_samecopy,value_pairs,value_factorials

DIRECT_EFFECTS={'adaptive_vs_conditional':DIRECT,'adaptive_vs_topic':('word_actor','word_taught_subject'),
     'always_vs_topic':('word_taught_language','word_taught_subject'),'trained_vs_plain':('choice_actor','choice_plain_choice'),
     'subject_topic':(CELLS[2],CELLS[0]),'language_topic':(CELLS[3],CELLS[1]),
     'plain_rewrite':(CELLS[1],CELLS[0]),'trained_rewrite':(CELLS[3],CELLS[2])}
LABELS=(*DIRECT_EFFECTS,'topic','rewrite')
GROUPS=('unchanged','different','total')
WHERE=ROOT/'coverage'
MARK=WHERE/'complete.json'


def interventions(a,b,different):
    assert a.shape==b.shape and different.shape==(a.shape[-1],)
    # left, right, left only on different, left only on same
    return np.stack((a,b,np.where(different,a,b),np.where(different,b,a)))


def credit(v):
    l,r,d,s=v.transpose(1,0)
    unchanged=((s-r)+(l-d))/2
    different=((d-r)+(l-s))/2
    np.testing.assert_allclose(unchanged+different,l-r,atol=1.e-12)
    return np.stack([unchanged,different,l-r],axis=-1)


def source():
    reported={};coverage=[]
    for t in TASKS:
        rec=read(WITNESSES);f=WITNESSES.parent/(t+'.json')
        assert rec['files'][t]==sha(f)
        actions=read(f)['receipts']
        d=result(PAIR,t,CLOSE)
        labels=training(t)[d['ix']]
        arms={}
        for key,(a,b) in DIRECT_EFFECTS.items():
            one,two=(pick(d,k)for k in (a,b))
            x,y=actions[a],actions[b]
            assert set(x)==set(y)
            diff=np.array([x.get(str(i))!=y.get(str(i))for i in range(len(labels))])
            shift=(one['pred']!=two['pred']).any(0)
            assert set(np.flatnonzero(shift))<=set(map(int,x))
            coverage.append(dict(task=t,pair=key,n=len(labels),read=len(x),different=int(diff.sum()),
                     fixed_swaps=int((~diff&shift).sum()),new_swaps=int((diff&shift).sum())))
            arms[key]=interventions(one['pred'],two['pred'],diff)
        reported[t]=dict(y=labels,arms=arms,k=d['p'].shape[-1],dates=d['dates'].tolist())
    return reported,coverage


def estimate(data_,weights):
    arr={}
    for name,group in data_['arms'].items():
        m,ns,n=group.shape
        s=matrices(data_['y'],group.reshape(-1,n),data_['k'],weights)[:,:,0]
        panel=s.reshape(len(weights),m,ns).mean(-1)
        arr[name]=credit(panel)
    arr['topic']=(arr['subject_topic']+arr['language_topic'])/2
    arr['rewrite']=(arr['plain_rewrite']+arr['trained_rewrite'])/2
    return np.stack([arr[k]for k in LABELS],axis=1)


def describe(v,block,t):
    for j,k in enumerate(LABELS):
        for i,key in enumerate(GROUPS):
            r=v[:,j,i]
            a,b,_=evaluator.bounds(r)
            u,w,_=evaluator.bounds(r,len(LABELS)*len(GROUPS))
            yield dict(task=t,block=block,left_minus_right=k,kind=key,f1=float(r[0]),lo=a,hi=b,
                  adjusted_lo=u,adjusted_hi=w)


def run():
    tic=monotonic()
    cfg=dict(version=sha(Path(__file__)),proof=sha(WITNESSES),trial=sha(snapshot(PAIR,CLOSE)),
         seed=SEED,seeds=list(SEEDS),repeats=REPS,blocks=list(BLOCKS),data=sha(SETUP))
    if MARK.exists():
        assert read(MARK)['spec']==cfg
        return
    assert not(OUT/'frozen.json').exists()
    d,coverage=source();out=[]
    for block in BLOCKS:
        weights=time_blocks({t:z['dates']for t,z in d.items()},CLOCK,block,REPS)
        total=0.
        for t,z in d.items():
            v=estimate(z,weights[t]);total=total+v
            out.extend(describe(v,block,t))
        total=total/len(TASKS)
        out.extend(describe(total,block,'equal7'))
        if block==BLOCKS[0]:
            for j,key in enumerate(LABELS):
                print(key,*(round(100*v,4)for v in total[0,j]),flush=True)
    publish(MARK,dict(spec=cfg,support=table(WHERE/'receipts.csv',coverage),
          effects=table(WHERE/'effects.csv',out),utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':ArgumentParser().parse_args();run()
