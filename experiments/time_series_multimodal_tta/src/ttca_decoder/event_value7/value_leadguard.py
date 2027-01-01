"""Require the observed variable AND a compatible horizon. A vague nearest neighbour is not an answer."""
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
from value_vicinity import (INDEX,ROOM,load as extensions,RULES,ORIGINAL,OLDER as BUFFER,
   NAME as METAR,TFX)
from value_outreach import FILE,CASES,PLAN,plans_ as enquiries,VERSUS
from value_pagefit import (reading as existing,mark as fitted,block,rolling,old_state,before,
    HORIZONS,TRACK,CLIP as CLAMP)
from value_pageledger import revised,score,LOG
from value_sensors import merge
import value_vicinity,value_pagefit,value_pageledger,value_outreach
import value_sensors
from value_data import fixed
from collections import OrderedDict
from hashlib import sha256
import re
from value_vicinity_read import extra,full,dossier
from value_precursor import vi,query as vectorize,storage,Vectors,sqlite3,closing,META,DB
from value_voices import signature,words
from value_outreach import POINTS
import value_vicinity_read,value_precursor,value_voices
from value_leadbank import ROOT,LIST,menu,descriptive,resolved,QUESTIONS,TAKE
from value_reportcheck import (Model,REVISION,SYSTEM,LIMIT,flock,LOCK_EX,LOCK_NB,hardware,ExitStack,
    write,request,w,VETO,FINISH,clean,MODEL_CACHE,opinion)
import value_relay,value_reportcheck,value_leadbank
from value_leadjudge import BODY as JUDGED,verdict,EXACT,RELATED,ANY
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin as reference
from value_purchases import weights,ENOUGH
from value_pagebid import credits,worth,deliver,SCORE,SKILL,VERSIONS
import value_leadjudge,value_pagebid,value_purchases,value_firmness
from value_leadpolicy import (history_ as lessons,MARK as PAYMENT,NEW,OLD,GAP,BLANK,QUOTE,
    TRIAL as PRIOR_TRIAL,estimate as automated,candidate as place,perform as automatic_return,AUTO)
from value_recipe import verify as decode
from value_leadbank import order as rank
from itertools import permutations
import value_leadpolicy
from value_leadcourse import (STUDY,PATH,THEMES,WORDS,split,plan,pools,suggestions,MODES,BASIC,
    CONTROL,LEARN,FALSE,PHRASING,SECTIONS,name_item)
import value_leadcourse
from value_leadindex import PROOF,lookup,PAIR,PREFIX,OTHER,BUDGET
import value_leadindex
from value_leadgrade import (TRIAL as COURSE,scores as estimate,plan_choice as formulate,
    bill as prior_bill,STAGE,PAIRED,MERGED,DEFAULT,PRE,REVIEW,PREDICTORS)
import value_leadgrade

BODY=PATH/'agreements.json'
LABELS=('Direct match. The named observable can be answered at the specified time with the stated record.',
        'Wrong time. Related subject, but the timing is incompatible, needs a later observation, or the '
        'requested interval cannot be established.',
        'Mismatch. Wrong subject, entity, place, field or document. Or the data is merely a proxy.')
ORDER=((0,1,2),(2,1,0))
ACTIONS=('direct','time','different','uncertain')


def prompt(t,query,card,order):
    return '\n'.join(('Before buying data, judge this exact query against ONE archive entry.',
          'Request: '+clean(query),'Catalogue: '+descriptive(card),
          'Check the instrument, location, type and issue horizon. Never substitute related products. '
          'A past observation cannot measure the future. An already issued forecast for a later period '
          'can be available. A match in time alone is insufficient. A different type of observation or '
          'unrelated publisher is a mismatch. Do not judge possible predictive skill.',
          *(c+': '+LABELS[k]for c,k in zip('ABC',order,strict=True)),
          'Reply with A, B or C only.'))


@lru_cache(1)
def jobs():
    tasks=lookup();work={};ids={}
    for t,requests in tasks.items():
        groups=[]
        for q in requests:
            options=[]
            for m in q['found']:
                item=menu(t)[m['index']]
                pair=[]
                for order in ORDER:
                    text=prompt(t,q['text'],item,order)
                    key=Model.key(text,3)
                    assert work.setdefault(key,(text,3))==(text,3)
                    pair.append(key)
                options.append(pair)
            groups.append(options)
        ids[t]=groups
    return work,ids


def setting():
    return dict(code=sha(Path(__file__)),parent=sha(PROOF),choices=list(LABELS),system=digest(SYSTEM),
             temperature=0.,top_p=1.,tokens=LIMIT,seed=SEED,seeds=list(SEEDS),revision=REVISION,
             helpers=[sha(Path(k.__file__))for k in (value_leadindex,value_reportcheck,value_relay)])


def run(physical):
    tic=monotonic();work,ids=jobs();spec=setting()
    print(utc(),len(work),'distinct comparisons',flush=True)
    if BODY.exists():
        assert read(BODY)['spec']==spec and read(BODY)['index']==ids
        return
    if physical is None:return
    assert not (OUT/'frozen.json').exists()
    MODEL_CACHE.mkdir(parents=True,exist_ok=True)
    with ExitStack()as stack:
        mutex=stack.enter_context((MODEL_CACHE/'run.lock').open('a+'))
        flock(mutex,LOCK_EX|LOCK_NB)
        # On ustc the physical RTX 3090 slots 0 and 1 are CUDA 2 and 3. Check again before loading.
        hardware(physical)
        engine=Model(MODEL_CACHE/'probabilities.sqlite',physical)
        stack.callback(engine.close)
        results=dict(engine.run('contract',list(work.values())))
        assert set(results)==set(work)
        publish(BODY,dict(spec=spec,index=ids,values=results,digest=digest(results),
               device=engine.device,utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def results():
    work,ids=jobs();report=read(BODY);votes=report['values']
    assert report['spec']==setting()and report['index']==ids and set(votes)==set(work)
    assert digest(votes)==report['digest']
    groups={}
    for t,cases in lookup().items():
        status=[]
        for q,keys in zip(cases,ids[t],strict=True):
            grades={}
            for evidence,(left,right)in zip(q['found'],keys,strict=True):
                a,b=int(np.argmax(votes[left])),int(np.argmax(votes[right][::-1]))
                grades[evidence['index']]=ACTIONS[a]if a==b else ACTIONS[-1]
            status.append(grades)
        groups[t]=status
    return groups


def print_results():
    outcomes=results()
    for t in TASKS:
        labels,q=prior_bill(t,'cal')
        j=labels.index(DEFAULT)
        reasons=[outcomes[t][v][k] for v,k in zip(q['query'][j],q['index'][j])if k>=0]
        print(t,len(reasons),dict(Counter(reasons)))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args();run(a.physical)
    if BODY.exists():print_results()
