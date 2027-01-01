"""Use the errors which earlier records could not discriminate to ask for a different public early warning."""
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
from value_pagetrial import (TRIAL as CURRENT,SUBJECT,AUTOMATION,FEE,archive as record)
from value_data import fixed,limits
import value_pagetrial
import re,json,csv,io,os
from datetime import date,datetime,timezone,timedelta
from collections import OrderedDict
from hashlib import sha256

PLAN=HOME/'outside'
FILE=PLAN/'enquire.json'
CASES=PLAN/'history.json'
VERSUS=('blind','taught','displaced')
POINTS=('warning','connection','release')
LENSES=(
 'Search for a directly observable development which warns of the outcome while the usual signals lag. '
 'Identify a concrete event series and where it could have been archived.',
 'Find a closely related entity or location where an observable change could PRECEDE a change at the target. '
 'Name the other entity or site, a visible indication and the public data source or archive in the query.',
 'Which specific report, announcement or piece of news from an independent publisher could change this '
 'assessment? Mention an archive and a development to search it for.')
GENERIC=('This is research planning. The event need not actually have happened. Do not use hindsight, '
         'assume an observation or write a prediction. Return only a concise Internet archive search query '
         'in 5 to 16 English words. Prefer specific observables, identifiers and publishers. No URLs, '
         'dates or explanations. If no such search is credible return STOP.')
COST=3
ENOUGH_PAIR=3
LAG=6


def old_issues(t,z,pairs,known,target):
    meta=menus(t);response,register,visible=pairs
    valid=(visible[known].sum(0)>=ENOUGH_PAIR)&(visible[target].sum(0)>=ENOUGH_PAIR)
    pickup=opinion(assessment(t))
    # Direct matching is stricter than this lesson filter. A hint never bypasses the present-time evidence check.
    index=np.flatnonzero(valid&(~pickup['excluded']))
    if not len(index):index=np.flatnonzero(valid)
    items=[]
    for j in index:
        left=response[known,j];right=response[target,j]
        shown=register[:,j][known|target]
        unique=len(set(x for x in shown if x))
        if unique<LAG:continue
        sep=(right.mean()-left.mean())/(.1+np.std(np.r_[left,right]))
        items.append(dict(title=meta[j]['title'],item=int(j),contrast=float(sep),versions=unique))
    used=set();out=[]
    for obj in sorted(items,key=lambda d:(-d['contrast'],d['item'])):
        source=meta[obj['item']]['issuer']
        if source in used:continue
        used.add(source);out.append(obj)
        if len(out)==COST:break
    return out


def evidence(t):
    if t not in informative():return []
    h=ledger(t)
    z=state(t,TRAIN);p=h['prob'];k=p.shape[1]
    a=vote(h['prior'],k);y=h['truth']
    q=box(z,MAXIMUM)[:,h['ix']]
    unable=~np.take_along_axis(q,y[None,:,None],axis=-1)[:,:,0].any(0)
    rows=[]
    for i,j in product(range(k),repeat=2):
        if i==j:continue
        # Repeat the same forecast contrast with and without its history of failures.
        known=(a==i)&(y==i);target=(a==i)&(y==j)
        hint=dict(source=i,destination=j,trials=int((a==i).sum()),errors=int(target.sum()),
              unreachable=int((target&unable).sum()),settled=int(h['end'].max()),
              vocab={},origin=SPEC[t]['classes'][i],other=SPEC[t]['classes'][j])
        delta=h['evidence'][:,:,j]-h['evidence'][:,:,i]
        record=h['receipt'];visible=h['usable']
        for control in (False,True):
            pack=[np.roll(r,len(y)//2,axis=0)if control else r for r in (delta,record,visible)]
            hint['vocab'][VERSUS[1+int(control)]]=old_issues(t,z,pack,known,target)
        rows.append(hint)
    return rows


def cfg():
    return dict(program=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),targets=list(TASKS),
            experience=sha(EARNED),mechanism=sha(BODY),bound=sha(NOTE),learn=sha(records(TRAIN)),
            sources=sha(SETUP),count=COST,minimum=ENOUGH_PAIR,rules=list(POINTS))


def prepare():
    tic=monotonic();spec=cfg()
    if CASES.exists():
        assert read(CASES)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    letters={}
    for t in TASKS:
        letters[t]=evidence(t)
        for row in letters[t]:assert row['settled']<state(t,CLOSE)['times'].min()
    publish(CASES,dict(spec=spec,history=letters,utc=utc(),seconds=monotonic()-tic))


def more(item,style):
    if style==VERSUS[0]:return ''
    text=[]
    for row in item['vocab'][style]:
        text.append(clean(row['title'])+' ('+format(row['contrast'],'+.2f')+')')
    return ('Among '+str(item['trials'])+' such resolved forecasts we missed the alternative '+
       str(item['errors'])+' times. In '+str(item['unreachable'])+' of those misses, the current reader could '
       'not revise that forecast even at its maximum strength. Earlier records and their standardized ability '
       'to distinguish those misses, higher is better: '+('; '.join(text)or 'no reliable record')+
       '. Seek a missing fact or a new independent observation. Do not simply repeat an earlier source.')


def prompt(t,r,style,which):
    return '\n'.join(x for x in ('Problem: '+SPEC[t]['question'],
      'Usual information: '+', '.join(fixed(t))+'.',
      'The forecaster suggests "'+r['origin']+'". Consider the alternative "'+r['other']+'".',
      more(r,style),LENSES[which],GENERIC)if x)


@lru_cache(1)
def jobs():
    history_=read(CASES)
    assert history_['spec']==cfg()
    return {t:{str(j):{label+'_'+kind:prompt(t,r,label,k)for label in VERSUS
                 for k,kind in enumerate(POINTS)}for j,r in enumerate(rows)}
             for t,rows in history_['history'].items()}


def specs():
    return dict(prompt=sha(Path(__file__)),inputs=sha(CASES),model=REVISION,system=digest(SYSTEM),
        seed=SEED,seeds=list(SEEDS),temperature=0.,top_p=1.,limit=LIMIT,engine=sha(Path(value_relay.__file__)))


@lru_cache(1)
def plans_():
    verified=decode(FILE,jobs(),specs())
    return {t:{j:{k:w.decode(y)for k,y in row.items()}for j,row in entries.items()}for t,entries in verified.items()}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--physical',type=int,choices=(0,1));p.add_argument('--inspect',action='store_true')
    cli=p.parse_args();prepare()
    print(utc(),len(request(jobs())[0]),'archive queries')
    if not cli.inspect:
        write(FILE,specs(),jobs(),cli.physical)
        for t,rows in plans_().items():print(t,dict(Counter(s for v in rows.values()for s,b in v.values())))
