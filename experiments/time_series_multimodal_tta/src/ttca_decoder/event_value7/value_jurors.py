"""Label-blind semantic review of physical coverage, shared with the strong automatic alternative."""
from value_data import (OUT,CACHE,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,
    np,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from datetime import datetime,timezone
from hashlib import sha1,sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import csv,gzip,lzma,json,os,re,time,requests
from value_wireclock import PLAN,scope
from value_validity import BASE,TRAIN,CLOSE,PHASES,prior,informative,state,STAMP
from value_validity import (history,controls,posterior,normal,residual,freeze,snapshot,pick,result,strict,
        review_calibration,absent,delivery,moved,UNIT,MAXIMUM,EPSILON,infer,evaluate,PRIMARY,INCUMBENT,
        PRIOR,origin,STUDY,AUTOMATIC,softmax,logit,expit,product,chain)
from value_purchases import weights,value,ENOUGH
from value_skills import logits
from value_data import training,fixed
import value_wireclock,value_validity,value_trials,value_assimilate,value_actionloss,value_purchases
from value_euroclose import (WHERE,VAULT,SIGN,LIST,SOURCE,H,DELAY,LATER,HISTORY,raw,positions)
from value_facets import collection,NOTE,POINT,AERO,PAPER
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_voices import words,token_score
from value_antecedent import project
import value_facets,value_euroclose,value_seek,value_recipe,value_voices
from value_regional import (HOME,RULES,CURRENT,CAUTION,EURO,DAYS,MIN,COLUMNS,EFFECTS,PHASE1,
    PHASE2,ASSIGN,CHUNK,period,before,desk,cards,mark as archives)
import value_regional
from scipy.special import ndtri
from value_regionalfit import (load as history_,mark as mature,training_data,forward,future,
        MATERIAL,NUMBERS,ERASE,EPS,readout)
from value_leadjudge import (Model,hardware,ExitStack,MODEL_CACHE)
import value_regionalfit,value_leadjudge

MARK=HOME/'jurisdiction.json'
ORDER=((0,1,2),(2,1,0))
WORDS=('Direct. Reports the phenomenon or leading measurements in the target population or location.',
       'Related. Credible same-system proxy or clear cross-market spillover, not a direct measurement.',
       'Unrelated. No concrete channel to this target. Common timing, a vague indirect story or coincidences do not count.')
LABELS=('direct','related','unrelated','inconsistent')


def heading(row):
    return ' '.join(x for x in (row['issuer'],row['subject'],row['source'])if x)


def opinion(t,record,order):
    return '\n'.join(('Forecast question: '+SPEC[t]['question'],
             'A real archive offers this released document or publication series: '+heading(record),
             'Illustrative fields: '+', '.join(record['fields'][:7]),
             'Before seeing any data decide whether it covers a relevant process for this target and horizon. '
             'Assume it was released on time. Judge only the content. Ignore sample correlations.',
             *(c+': '+WORDS[j]for c,j in zip('ABC',order,strict=True)),'Reply with A, B or C only.'))


@lru_cache(1)
def jobs():
    work={};index={}
    for t in TASKS:
        rows=[]
        for d in desk(t)[1] if t in informative()else []:
            choices=[]
            for order in ORDER:
                text=opinion(t,d,order)
                key=Model.key(text,3)
                assert work.setdefault(key,(text,3))==(text,3)
                choices.append(key)
            rows.append(choices)
        index[t]=rows
    return work,index


def config():
    return dict(code=sha(Path(__file__)),books=sha(archives(CURRENT)),engine=sha(Path(value_leadjudge.__file__)),
        seed=SEED,seeds=list(SEEDS),choices=list(WORDS),system=digest(SYSTEM),tokens=LIMIT,model=REVISION,
        temperature=0.,top_p=1.)


def run(physical):
    tic=monotonic();work,ix=jobs();spec=config()
    print(utc(),len(work),'different requests',flush=True)
    if MARK.exists():
        assert read(MARK)['spec']==spec and read(MARK)['index']==ix
        return
    if physical is None:return
    assert not (OUT/'frozen.json').exists()
    MODEL_CACHE.mkdir(parents=True,exist_ok=True)
    with ExitStack()as stack:
        mutex=stack.enter_context((MODEL_CACHE/'run.lock').open('a+'))
        flock(mutex,LOCK_EX|LOCK_NB)
        # Only RTX 3090. Physical 0 and 1 are CUDA 2 and 3 on this machine. Also checked within Model.
        hardware(physical)
        engine=Model(MODEL_CACHE/'probabilities.sqlite',physical)
        stack.callback(engine.close)
        results=dict(engine.run('jurisdiction',list(work.values())))
        assert set(results)==set(work)
        publish(MARK,dict(spec=spec,index=ix,values=results,digest=digest(results),
                 device=engine.device,utc=utc(),seconds=monotonic()-tic))


def agreed(a,b):
    a,b=np.array(a),np.array(b)[::-1]
    assert a.shape==b.shape==(3,) and np.isfinite(a).all()and np.isfinite(b).all()
    if (a==a.max()).sum()!=1 or (b==b.max()).sum()!=1:return LABELS[-1]
    return LABELS[np.argmax(a)]if np.argmax(a)==np.argmax(b)else LABELS[-1]


@lru_cache(1)
def verdict():
    work,index=jobs();d=read(MARK);votes=d['values']
    assert d['digest']==digest(votes)and d['index']==index and set(votes)==set(work)and d['spec']==config()
    return {t:[agreed(votes[l],votes[r])for l,r in group]for t,group in index.items()}


def shortlist(t):
    a=desk(t)[0]['offer']
    if t not in informative():return np.zeros(len(a),bool)
    return np.isin(np.array(verdict()[t])[a],LABELS[:2])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    run(a.physical)
    if MARK.exists():
        for t,s in verdict().items():
            candidates=[r['issuer']for r,x in zip(desk(t)[1],s)if x in LABELS[:2]]
            print(t,dict(Counter(s)),candidates,flush=True)
