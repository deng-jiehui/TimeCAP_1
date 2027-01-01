"""Direct mechanism diagnostic. The dispatcher can decline every forecast, so assign issuers independently."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
    training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_backcast import absent,delivery,moved
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,infer,evaluate)
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin
from value_purchasestudy import TRIAL as STUDY
from value_stipulate import TRIAL as AUTOMATIC
from value_cardsheet import load as issues,MARK as TABLES
from value_casebook import resolve
from scipy.special import softmax,logit,expit
from itertools import product,chain
import value_cardsheet,value_assimilate,value_casebook,value_trials,value_actionloss
from value_validity import (HOUSE,CLOCK,UNITARY,MEASURES,FORWARD,STRIDE,FIRST,NEED,BASE,
       METRICS as raw_fields,prior,marker as document,lock as archive,load as risk,frames)
from value_pagefit import gain
from value_skills import logits
from value_purchases import weights,value,ENOUGH
import value_validity,value_pagefit,value_purchases
from value_windowreader import (DEST,EXCLUDE,open_,marker,BASIS)
from value_askwhen import questions,QUESTIONS,STYLE,ROLES,w
from value_voices import token_score,words
import value_windowreader,value_askwhen,value_voices
import re
from value_windowpolicy import TRIAL as ACTIVE,deliver,allowed,ASK,ALL
import value_windowpolicy

NAME='windowtest'
COMPARE=HOUSE/'mechanism'


def assigned(t,z):
    issuers=np.array([j for j,r in enumerate(issues(t))if r['axis']==FORWARD],int)
    if t not in informative()or not len(issuers):return np.full(len(z['ix']),-1,int)
    # Randomized in advance by stable sample ID, never using the availability of this day's report.
    ix=[int(digest([SEED,t,str(v)])[:16],16)%len(issuers)for v in z['ids']]
    route=issuers[ix]
    return np.where(allowed(t,z)[np.arange(len(route)),route],route,-1)


def trials(t,s):
    prev=result(ACTIVE,t,s)
    z=origin(t,s,PRIMARY)
    route=assigned(t,z)
    d={k:pick(prev,k)for k in (PRIOR,PRIMARY,ASK,ALL)}
    for a in BASIS:
        d[a]=deliver(t,s,z,route,a,False)
        d[a+'_retain']=deliver(t,s,z,route,a,True)
        for field in ('request','observed','asked'):np.testing.assert_array_equal(d[CLOCK][field],d[a][field])
    return d


def details(s):
    rows=[]
    for t in TASKS:
        u=result(NAME,t,s)
        flag=np.array([r['axis']==FORWARD for r in issues(t)],bool)
        for a in (ASK,ALL,CLOCK,UNITARY,EXCLUDE,CLOCK+'_retain',UNITARY+'_retain'):
            piece=pick(u,a)
            j=piece['request'][0];obs=piece['observed'][0]
            rows.append(dict(task=t,arm=a,queries=int((j>=0).sum()),hits=int(obs.sum()),
               forecast=int((obs&flag[j]).sum()),active=int((piece['step']>0).any(0).sum()),
               changed=int((piece['pred']!=pick(u,PRIMARY)['pred']).any(0).sum())))
    report=COMPARE/s/'matching.json'
    if not report.exists():publish(report,dict(source=sha(snapshot(NAME,s)),table=table(report.with_suffix('.csv'),rows)))
    for a in (ASK,ALL,CLOCK,UNITARY,EXCLUDE):
        print(a,*(sum(v[field]for v in rows if v['arm']==a)for field in ('queries','hits','forecast','active','changed')))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES);s=p.parse_args().stage
    spec=dict(code=sha(Path(__file__)),learner=sha(Path(value_windowpolicy.__file__)),
           seed=SEED,policy=sha(snapshot(ACTIVE,s)),stages=sha(marker(s)))
    freeze(NAME,s,spec,trials,False)
    if s==CLOSE:review_calibration(NAME)
    details(s)
