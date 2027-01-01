"""Counterfactual content exposure, symmetric verdict consistency and realized fallback per paired arm."""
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

DEST=ROOT/'checks'


def counts(s):
    d=archive(s);answers=survey(s);totals=defaultdict(Counter)
    for k,item in d['materials'].items():
        t=item['task'];m=totals[t,item['service']];m['total']+=1
        if k not in answers:m['missing']+=1;continue
        x=answers[k]
        a,b=x.argmax(-1)
        if a!=b:m['disagree']+=1
        elif a==NEUTRAL:m['neutral']+=1
        elif value_commonread.signed_evidence(x)==0.:m['ties']+=1
        else:m[('lower','neutral','higher')[a]]+=1
    for (t,source),m in sorted(totals.items()):
        yield dict(stage=s,task=t,source=source,**{k:m[k]for k in
             ('total','lower','higher','neutral','disagree','ties','missing')})


def stages(s):
    d=archive(s);v=survey(s)
    for t in TASKS:
        z=origin(t,s,PRIMARY)
        for method in NAMES:
            q=result(label(method),t,s)
            for name in EQUAL:
                x=pick(q,name)
                receipts=d['lines'][t][name]
                ok=np.asarray([bool(k)and k in v for k in receipts])
                claim=np.asarray([k in v and value_commonread.signed_evidence(v[k])!=0. for k in receipts],bool)
                ask=x['asked'][0];obs=x['observed'][0]
                changed=np.any(x['p']!=z['p'],axis=(0,2))
                strict(z,x)
                if method in (SEMANTIC,LEARNED,FULL,RESIDUAL):assert not np.any(changed&~claim)
                assert not np.any(changed&~obs)
                yield dict(task=t,reader=method,arm=name,n=len(ok),asked=int(ask.sum()),unasked=int((~ask).sum()),
                    delivered=int(obs.sum()),miss=int((ask&~obs).sum()),missing=int((obs&~ok).sum()),
                    clear=int(claim.sum()),rejected=int((obs&~changed).sum()),adopted=int(changed.sum()),
                    altered=int(np.any(x['pred']!=z['pred'],axis=0).sum()))


def run(s):
    tic=monotonic();f=DEST/s/'complete.json'
    cfg=dict(code=sha(Path(__file__)),s=s,seed=SEED,seeds=list(SEEDS),training=sha(signed(TRAIN)),
            stage=sha(signed(s)),trials={k:sha(snapshot(label(k),s))for k in NAMES})
    if f.exists():
        assert read(f)['spec']==cfg
        return
    votes=list(chain(counts(TRAIN),counts(s)))
    rows=list(stages(s))
    for v in (TRAIN,s):
        print(v,*(sum(r[k]for r in votes if r['stage']==v)
                  for k in ('total','lower','higher','neutral','disagree','ties','missing')))
    for k in NAMES:
        print(k,*(sum(r[f_]for r in rows if r['reader']==k and r['arm']==DIRECT[0])for f_ in
             ('n','asked','delivered','missing','clear','rejected','adopted','altered')))
    publish(f,dict(spec=cfg,verdict=table(f.parent/'consistency.csv',votes),
        recovery=table(f.parent/'changes.csv',rows),seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)
