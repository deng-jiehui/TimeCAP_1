"""Can this archive actually answer the requested question? A catalogue is not an available observation."""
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

BODY=ROOT/'availability.json'
LABELS=('The specific record could answer this request directly with the stated data.',
        'The record could offer a related proxy only. It misses a requested field, site, instrument, period or source.',
        'This is unrelated or incapable of providing applicable evidence.')
EXACT='direct'
RELATED='possible'
ANY='independent'
ORDER=((0,1,2),(2,1,0))


def prompt(t,query,card,order):
    return '\n'.join((
         'You are checking a catalogue before searching an archive. Forecast target: '+SPEC[t]['question'],
         'Specific information requested: '+clean(query),
         'Entry with examples of available fields: '+descriptive(card),
         'Could the data in this entry satisfy the request? Do not assume any extra fields. The name of a '
         'publisher alone is insufficient. Check the document type, source restriction, variable, location '
         'and time. A different form or report from the right institution may be inapplicable. '
         'For a broad prediction question, direct outlooks for that outcome count as direct, related '
         'drivers as proxies. Ignore the future availability of a particular issue.',
         *(c+': '+LABELS[k]for c,k in zip('ABC',order,strict=True)),
         'Reply only with A, B or C.'))


@lru_cache(1)
def jobs():
    tasks=resolved();work={};ids={}
    for t,requests in tasks.items():
        groups=[]
        for q in requests:
            options=[]
            for m in q['matches']:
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
    return dict(code=sha(Path(__file__)),parent=sha(LIST),choices=list(LABELS),system=digest(SYSTEM),
             temperature=0.,top_p=1.,tokens=LIMIT,seed=SEED,seeds=list(SEEDS),revision=REVISION,
             helpers=[sha(Path(k.__file__))for k in (value_leadbank,value_reportcheck,value_relay)])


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
        results=dict(engine.run('outlet',list(work.values())))
        assert set(results)==set(work)
        publish(BODY,dict(spec=spec,index=ids,values=results,digest=digest(results),
               device=engine.device,utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def verdict():
    work,ids=jobs();report=read(BODY)
    votes=report['values']
    assert report['spec']==setting()and report['index']==ids and set(votes)==set(work)
    assert digest(votes)==report['digest']
    result={}
    for t,requests in resolved().items():
        groups=[]
        for q,keys in zip(requests,ids[t],strict=True):
            raw=np.array([[votes[a],votes[b][::-1]]for a,b in keys],float).reshape(-1,2,3)
            ratings=opinion(raw)
            doc=[]
            for j,m in enumerate(q['matches']):
                doc.append(m|{k:float(v[j])for k,v in ratings.items()})
            groups.append(q|dict(matches=doc))
        result[t]=groups
    return result


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    run(a.physical)
    if BODY.exists():
        for t,cases in verdict().items():
            for key in QUESTIONS:
                rows=[r['matches']for r in cases if r['variant']==key]
                print(t,key,len(rows),*(sum(any(m[k]for m in row)for row in rows)for k in (EXACT,RELATED)))
