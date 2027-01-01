"""Paired effects of topic learning and rewriting under one reader, and relative to retrieval timing."""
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
from value_actionloss import partitions,control
from value_pagefit import gain as regression
from value_speechbank import BLOCK as STOPWORDS
import value_pagefit
from value_commonread import (AGE,WORDS,LEARNED,SEMANTIC,FULL,SOFT,RESIDUAL,BASIC,NEURAL,NAMES,
     PENALTY,SMALL,NEUTRAL,PLAN,approval,prior_log,propose,label)
import value_commonread

FOLDER=ROOT/'matched_effects'
BASELINE=AGE
LEFT,RIGHT=DIRECT
PRIMARY_PAIRS=((LEFT,PRIOR),(LEFT,PRIMARY),DIRECT,(CELLS[2],CELLS[0]),(CELLS[3],CELLS[1]),
   (CELLS[3],CELLS[2]),(CELLS[1],CELLS[0]),('word_actor','word_taught_subject'))
KEYS=tuple(dict.fromkeys(chain.from_iterable(PRIMARY_PAIRS)))
AUX=('timing_actor','timing_auto')
NAMED={'direct':(1.,-1.,0.,0.,0.,0.),'topic':(0.,0.,-.5,-.5,.5,.5),
       'rewrite':(0.,0.,-.5,.5,-.5,.5),'interaction':(0.,0.,1.,-1.,-1.,1.)}


def combined(mode,other):
    assert mode.shape==other.shape and mode.shape[-1]==6
    basis=np.array(list(NAMED.values()))
    values=(mode-other)@basis.T
    return values


def pressure(t,reader):
    current=result(reader,t,CLOSE)
    baseline=result(label(BASELINE),t,CLOSE)
    arms={k:pick(current,k)for k in KEYS}
    for to,start in zip(AUX,DIRECT):
        z=pick(baseline,start)
        arms[to]=z
    for key in (*CELLS,*DIRECT):
        a=pick(baseline,key)
        for k in ('asked','observed','request'):np.testing.assert_array_equal(a[k],arms[key][k])
    return align(current,arms),training(t)[current['ix']]


def contrasts(readers,stem):
    tic=monotonic();inputs={k:sha(snapshot(k,CLOSE))for k in (*readers,label(AGE))}
    cfg=dict(code=sha(Path(__file__)),trials=inputs,readers=list(readers),seed=SEED,seeds=list(SEEDS),
             blocks=list(BLOCKS),replicas=REPS)
    out=FOLDER/stem;mark=out/'complete.json'
    if mark.exists():
        assert read(mark)['spec']==cfg
        return
    assert not(OUT/'frozen.json').exists()
    cases={}
    for t in TASKS:
        q={k:result(k,t,CLOSE)for k in inputs}
        v=np.stack([[pick(z,k)['pred']for k in (*DIRECT,*CELLS)]for z in q.values()])
        old=q[label(AGE)]
        for z in q.values():
            for k in (*DIRECT,*CELLS):
                for f in ('asked','observed','request'):
                    np.testing.assert_array_equal(pick(z,k)[f],pick(old,k)[f])
        cases[t]=(v,old['dates'].tolist(),old['p'].shape[-1],training(t)[old['ix']])
    keys=list(inputs)
    active=[keys.index(m)for m in readers];control=keys.index(label(AGE))
    rows=[]
    for block in BLOCKS:
        w=time_blocks({t:v[1]for t,v in cases.items()},CLOCK,block,REPS);by={}
        for t,(v,_,k,y)in cases.items():
            # Separate calls keep the maximum temporary array small.
            scored=[]
            for a in v:
                r=matrices(y,a.reshape(-1,len(y)),k,w[t])[:,:,0]
                scored.append(r.reshape(len(r),len(a),len(SEEDS)).mean(2))
            x=np.stack(scored,axis=1)
            d=combined(x[:,active,:],np.broadcast_to(x[:,control:control+1],x[:,active,:].shape))
            by[t]=d
        by['equal7']=np.stack(list(by.values())).mean(0)
        for t,v in by.items():
            for i,mode in enumerate(readers):
                for j,e in enumerate(NAMED):
                    r=v[:,i,j]
                    a,b,_=evaluator.bounds(r)
                    al,ah,_=evaluator.bounds(r,len(readers)*len(NAMED))
                    rows.append(dict(task=t,reader=mode,effect=e,block=block,net=float(r[0]),
                           lo=a,hi=b,adjusted_lo=al,adjusted_hi=ah))
                    if t=='equal7'and block==BLOCKS[0]:
                        print(mode,e,*(round(100*n,4)for n in (r[0],a,b,al,ah)),flush=True)
    publish(mark,dict(spec=cfg,effects=table(out/'minus_time.csv',rows),seconds=monotonic()-tic,utc=utc()))


def run(name):
    tic=monotonic();out=FOLDER/name
    pairs=PRIMARY_PAIRS+(((LEFT,AUX[0]),(RIGHT,AUX[1]))if name!=label(BASELINE)else ())
    cfg=dict(code=sha(Path(__file__)),source=sha(snapshot(name,CLOSE)),method=sha(snapshot(label(AGE),CLOSE)),
        scorer=sha(Path(value_pairs.__file__)),factor=sha(Path(value_factorials.__file__)),
        pairs=[list(v)for v in pairs],seed=SEED,seeds=list(SEEDS),blocks=list(BLOCKS),replicas=REPS)
    f=out/'complete.json'
    if f.exists():
        r=read(f)
        assert r['spec']==cfg
        for k,h in r['files'].items():assert sha(out/(k+'.csv'))==h
        return
    assert not(OUT/'frozen.json').exists()
    arrays={};truth={}
    for t in TASKS:arrays[t],truth[t]=pressure(t,name)
    result_=comparisons(arrays,truth,pairs=pairs)
    for r in result_['factorial']+result_['paired']:
        if r['task']=='equal7'and r['block']==BLOCKS[0]:
            if 'left'in r and r['left']!=LEFT:continue
            print(name,r.get('effect',r.get('right')),*(round(r[k]*100,4)
              for k in ('f1','f1_lo','f1_hi','f1_adjusted_lo','f1_adjusted_hi')),
              r.get('fixes',''),r.get('harms',''),r.get('mcnemar_p',''),flush=True)
    save_summary(out,result_,cfg,tic)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('trials',nargs='+')
    p.add_argument('--subtract',default='')
    a=p.parse_args()
    if a.subtract:contrasts(a.trials,a.subtract)
    else:
        for trial in a.trials:run(trial)
