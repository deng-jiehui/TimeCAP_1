"""Lock all readers, decisions, fees and controls as paired training-period forecasts before scoring."""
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
from value_reportcheck import (ROOT,BODY,MODEL_CACHE,blurb,menus,assessment,opinion)
import value_reportcheck
from value_pagebid import (GENERIC,LIKELY,PREFERRED,WEIGHTED,VERSIONS,DAYCOUNT,BASE,SCORE,COST,PLEDGE,
    ALL,FUTURE,HIDDEN,CARRY,IGNORE,ADMIT,NOCHARGE,OFF,ALWAYS,NARROW,SKILL,CLOSED,OBJECTIVES,RELEVANCE,
    credits,income,worth,signals,importance,select,audit,deliver,settle)
import value_pagebid

TRIAL='pagetrial'
BILL=ROOT/'allocation'
AUTOMATION='automatic'
SUBJECT='relevant'
FEE='same_payment'
STATIC='pooled'
MEASURE='trigger'
PERSPECTIVE=(LOG,FLIP,PRESERVE,RATIO)
ON=(BASE,INCUMBENT,PRIOR)


def settings(reader):
    # relevance, credit, objective and reader are common. Only the named decision varies.
    yield SUBJECT,{}
    yield AUTOMATION,dict(rank=GENERIC)
    yield STATIC,dict(rank=GENERIC,pooled=True)
    yield FEE,dict(rank=GENERIC,priced=True)
    yield 'static_payment',dict(rank=GENERIC,pooled=True,priced=True)
    yield 'direct',dict(rank=PREFERRED)
    yield 'strength',dict(rank=WEIGHTED)
    yield 'repeated_receipts',dict(count=DAYCOUNT)
    yield 'repeated_auto',dict(count=DAYCOUNT,rank=GENERIC)
    yield 'newer',dict(goal=ADMIT)
    yield 'proper',dict(goal=SKILL)
    yield 'price',dict(cost=True)
    yield 'ignore_post',dict(post=ALWAYS)
    yield 'ignore_pre',dict(hard=True)
    yield 'force',dict(hard=True,post=ALWAYS)
    yield 'mask',dict(original=HIDDEN)
    yield 'carry',dict(original=CARRY)
    yield 'temperature',dict(blind=True)


def slate(t,s,z,d,reader):
    rows={};notes={}
    for name,kw in settings(reader):
        when=kw.pop('original',FUTURE);post=kw.pop('post',OFF);hard=kw.pop('hard',False)
        same=kw.pop('priced',False);prior=kw.pop('blind',False)
        price=importance(d,reader,**kw)
        route=select(d,price,notes[SUBJECT]['action']if same else None,hard)
        linked=prior or when!=FUTURE
        consent=notes[SUBJECT]['adopt']if linked else None
        out,record=settle(t,s,z,d,route,CALIBRATE if prior else reader,kw.get('count',VERSIONS),post,when,consent)
        if same or linked:np.testing.assert_array_equal(record['tariff'],notes[SUBJECT]['tariff'])
        if linked:
            for k in ('action','receipt','stamp','adopt'):
                np.testing.assert_array_equal(record[k],notes[SUBJECT][k])
        rows[name]=out;notes[name]=record
    np.testing.assert_array_equal(rows['mask']['p'],z['p'])
    return rows,notes


def spec(s):
    return dict(stage=s,seed=SEED,seeds=list(SEEDS),prior=sha(snapshot(AUTOMATIC,s)),old=sha(snapshot(OLDER,s)),
          search=sha(BODY),rewards=sha(EARNED),materials=sha(stamp(s)),design=dict(settings(LOG)),
          readers=list(PERSPECTIVE),incumbents=list(ON),programs=[sha(Path(m.__file__))for m in
                    (value_pageledger,value_pagebid,value_reportcheck)],code=sha(Path(__file__)))


def archive(t,s,info):
    f=BILL/s/(t+'.json');q=f.with_suffix('.npz')
    bundle={k:np.stack([row[k]for row in info.values()])for k in next(iter(info.values()))}
    if not q.exists():save_npz(q,**bundle)
    else:
        with np.load(q,allow_pickle=False)as prev:
            for k,v in bundle.items():np.testing.assert_array_equal(v,prev[k])
    note=dict(order=list(info),spec=spec(s),sha=sha(q))
    if not f.exists():publish(f,note)
    else:assert read(f)==note


def suite(t,s):
    tic=monotonic();all_={};notes={}
    for before in ON:
        z=baseline(t,s,before)
        all_[before]=absent(z)
        d=signals(t,z)
        for reader in PERSPECTIVE:
            # On the secondary priors retain the two relevant settings and strong automated controls.
            if before!=BASE and reader not in (LOG,FLIP):continue
            prefix=(''if before==BASE else before+'_')+reader+'_'
            rows,log=slate(t,s,z,d,reader)
            for k,item in rows.items():
                if before!=BASE and k not in (SUBJECT,AUTOMATION,STATIC,FEE,'mask','carry','temperature'):continue
                name=prefix+k
                all_[name]=item;notes[name]=log[k]
    archive(t,s,notes)
    print(utc(),t,len(notes),round(monotonic()-tic,1))
    return all_


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    s=p.parse_args().stage
    freeze(TRIAL,s,spec(s),suite,False)
    if s==CLOSE:review_calibration(TRIAL)
