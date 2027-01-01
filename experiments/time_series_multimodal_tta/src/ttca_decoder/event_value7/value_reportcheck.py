"""Audit mechanisms without revealing the item's training return. Reverse the labels to control answer order."""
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
from value_units import temperature,calibrated
from value_atlas import BOOK
from value_sensors import INVENTORY
from value_speechbank import SIGN
from scipy.optimize import minimize
from scipy.special import logsumexp
import value_units,value_sensors,value_atlas,value_speechbank
from value_pagefit import (HOME,MODEL,HORIZONS,BATCH,RIDGE,CLIP,TOL,TRACK,mark as stamp,reading)
from value_neweditions import past_clock
from value_firmness import origin as baseline
from value_skills import logits
import value_pagefit
from value_pageledger import (NOTE_ as EARNED,MODES,LOG,DIFF,RATIO,FLIP,PRESERVE,LABEL,CALIBRATE,GRID,
       classes,revised,score,history_ as ledger)
from value_relay import (Model,SYSTEM,LIMIT,REVISION,flock,LOCK_EX,LOCK_NB,ExitStack,hardware,write,
         request,w,VETO,FINISH,clean,regular)
from value_recipe import verify as decode
from value_data import CACHE
import value_pageledger,value_relay

ROOT=HOME/'interpretation'
BODY=ROOT/'semantic.json'
MODEL_CACHE=CACHE/'judgement'
BLURB=6
RELEVANCE=(
  'The source can supply direct and applicable evidence about this target.',
  'The source could provide indirect evidence about a related driver.',
  'This source is unrelated to the forecast, inapplicable or about a different target.')


def blurb(d):
    terms=d['terms']
    return clean('Publication: '+str(d['title'])+'. Issuer or identifier: '+str(d['issuer'])+
         '. Time span or collection: '+str(d['axis'])+'. Examples of archived fields: '+
         ', '.join(str(v)for v in terms[:BLURB])+'.')


def prompt(t,d,reverse):
    labels=[RELEVANCE[j]for j in ((2,1,0)if reverse else (0,1,2))]
    return '\n'.join(('Forecast: '+SPEC[t]['question'],
           'Fixed background: '+', '.join(regular(t))+'.',
           'We can retrieve ONE additional archived observation, if available by the cutoff. '
           'Judge the specific subject, horizon and geographic or market scope of the proposed source. '
           'The archive can contain irrelevant records. Chance correlations do not qualify. '
           'Ignore the possibility of accidental predictability. Do not forecast the answer.',
           blurb(d),*(tag+': '+text for tag,text in zip('ABC',labels)),
           'Respond only with A, B or C.'))


@lru_cache(7)
def menus(t):return reading(t,TRAIN)[0]


@lru_cache(1)
def jobs():
    work={};ids={}
    for t in TASKS:
        rows=[]
        for item in menus(t):
            pair=[]
            for reverse in [False,True]:
                text=prompt(t,item,reverse)
                k=Model.key(text,3)
                assert work.setdefault(k,(text,3))==(text,3)
                pair.append(k)
            rows.append(pair)
        ids[t]=rows
    return work,ids


def cfg():
    return dict(release=sha(stamp(TRAIN)),code=sha(Path(__file__)),parent=sha(Path(value_relay.__file__)),
           order=[[0,1,2],[2,1,0]],system=digest(SYSTEM),revision=REVISION,tokens=LIMIT,
           seed=SEED,seeds=list(SEEDS),temperature=0.,top_p=1.)


def run(physical,inspect):
    tic=monotonic();spec=cfg()
    work,ids=jobs()
    print(utc(),{t:len(v)for t,v in ids.items()},len(work),'distinct requests')
    if inspect:return
    if BODY.exists():
        assert read(BODY)['spec']==spec and read(BODY)['index']==ids
        return
    assert not (OUT/'frozen.json').exists()
    MODEL_CACHE.mkdir(parents=True,exist_ok=True)
    with ExitStack()as stack:
        mutex=stack.enter_context((MODEL_CACHE/'run.lock').open('a+'))
        flock(mutex,LOCK_EX|LOCK_NB)
        # ustc only: physical 0 and 1 are CUDA indices 2 and 3. Check UUID and actual 3090 before loading.
        hardware(physical)
        engine=Model(MODEL_CACHE/'probabilities.sqlite',physical)
        stack.callback(engine.close)
        results=dict(engine.run('relevance',list(work.values())))
        assert set(results)==set(work)
        publish(BODY,dict(spec=spec,index=ids,values=results,digest=digest(results),
               device=engine.device,utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def assessment(t):
    work,ids=jobs()
    report=read(BODY);votes=report['values']
    assert report['spec']==cfg()and report['index']==ids and set(votes)==set(work)and digest(votes)==report['digest']
    return np.asarray([[votes[k],votes[j][::-1]]for k,j in ids[t]],float).reshape(-1,2,3)


def opinion(raw):
    assert raw.shape[1:]==(2,3)
    np.testing.assert_allclose(raw.sum(-1),1.,atol=1.e-6)
    modes=raw.argmax(2)
    scores=raw.mean(1)
    return dict(independent=np.ones(len(raw)),direct=(modes==0).all(1),possible=(modes!=2).all(1),
           mean=scores[:,0]+.5*scores[:,1],excluded=(modes==2).all(1))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--inspect',action='store_true');p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args();run(a.physical,a.inspect)
    if not a.inspect:
        for t in TASKS:
            v=opinion(assessment(t))
            print(t,len(v['mean']),int(v['direct'].sum()),int(v['possible'].sum()))
