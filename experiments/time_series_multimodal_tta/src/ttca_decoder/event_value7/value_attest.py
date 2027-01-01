"""Two label-free checks before retrieval: exactly what is being observed, and is the request fulfilled?

Use cyclic permutations to balance all positions, including the middle. Neither the realised
measurement nor its historical return enters these checks. The field prior is shared with automation.
"""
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
from value_jurors import verdict,shortlist,LABELS,heading,MARK as COVERAGE
from value_index import storage,vi,query as vectorize,signature,META
import value_jurors,value_index
from value_editor import (BRAIN,THEME,PHRASE,INK,SELF,BLIND,NOISE,STYLES,SUPPORT,RIVAL,SLOTS,
    BANK,questions,ref,importance,menu,cite,dest as manuscripts,answers)
import value_editor
from value_regionindex import routes,located,report,plain
import value_regionindex
from value_offerdesk import (PLACE,AGENT,FAST,AUTO,SOURCE_MATCH,CALENDAR,PERMITTED,POLICIES,
       QUESTION,PRIORITY,SOFT,WITHOUT,PREVIOUS,RAW,REWRITTEN,NO_GATE,FORCE,FORCED,REPLAY,STALE,HIDE,
       STAMP_ONLY,permitted,soft,score,candidates,lookup,best,match,all_plans,execute)
import value_offerdesk
from value_jurors import ORDER
from value_editor import context
import value_fieldtrace

OUTPUT=HOME/'audit'
ALIGN='entailment'
CONTENT='observation'
KINDS=(ALIGN,CONTENT)
ROTATION=((0,1,2),(1,2,0),(2,0,1))
STATES={ALIGN:('answers','nearby','different'),CONTENT:('useful','ambiguous','unsupported')}
OPTIONS={ALIGN:(
        'Direct answer. The returned field actually measures the essential requested fact at the requested horizon.',
        'Related but not sufficient, an indirect proxy, or not enough information to establish a requested detail.',
        'Incompatible subject, instrument, region, statistic, date or horizon.'),
    CONTENT:(
        'A substantive measurement with a clear physical, economic or reporting link to the event, including a relevant proxy.',
        'Possibly useful but indirect, ambiguous or context dependent and insufficient alone.',
        'Different system or location without a meaningful link, or a generic word, boilerplate or formatting artifact.')}
RECEIPT={POINT:'A point forecast applicable to the target area, evaluated over the next forecast day.',
   AERO:'An airport forecast near the target city, restricted to the forecast interval.',
   PAPER:'Frequency of a single word in the newest available announcement. No sentence or numerical measure is returned.',
   EURO:'Most recent regional daily close known at decision time, with the indicated statistic. Not intraday.'}


def description(row):
    return report(row)+'. '+RECEIPT[row['source']]


def task(which,t,row,order,text=None):
    if which==ALIGN:
        body=('A researcher requests: '+text+'\nFound field: '+description(row)+
             '\nCan this one field answer the requested measurement? Focus on the requested observable, '
             'not the asserted consequence or the truth of the hypothesis. Distinguish level from change, '
             'mention from numeric value, previous close from intraday. Do not silently substitute assets.')
    else:
        body=('Decision: '+SPEC[t]['question']+'\nAvailable measurement: '+description(row)+
             '\nIs this a meaningful specific indicator to check before answering? It need not predict alone. '
             'For word frequencies distinguish informative event language from connective words. '
             'Assume a correct publication clock. No observed numbers or empirical returns are available.')
    return '\n'.join((body,*(s+': '+OPTIONS[which][i]for s,i in zip('ABC',order,strict=True)),
                      'Respond only with A, B or C.'))


def pairs(t,which):
    if t not in informative():return
    if which==CONTENT:
        for j,r in enumerate(cards(t)):yield j,r,None
        return
    records=cards(t)
    for phase in EFFECTS:
        q=routes(phase)
        for group,arm in q['entries'][t].items():
            for style,pair in arm.items():
                for kind,details in pair.items():
                    for j in details['matched']:yield j,records[j],details['text']
        for item in q['plain'][t]:
            for j in item['matched']:yield j,records[j],item['text']


def identity(index,text):
    return str(int(index))if text is None else digest([int(index),text])


@lru_cache(2)
def jobs(which):
    todo={};book={}
    for t in TASKS:
        slots={}
        for j,row,text in pairs(t,which):
            k=identity(j,text)
            if k in slots:continue
            tokens=[]
            for order in ROTATION:
                q=task(which,t,row,order,text)
                sig=Model.key(q,3)
                assert todo.setdefault(sig,(q,3))==(q,3)
                tokens.append(sig)
            slots[k]=tokens
        book[t]=slots
    return todo,book


def config(which):
    return dict(code=sha(Path(__file__)),which=which,options=list(OPTIONS[which]),
      permutations=[list(q)for q in ROTATION],engine=sha(Path(value_leadjudge.__file__)),
      documents=sha(archives(CURRENT)),queries=[sha(located(p))for p in EFFECTS]if which==ALIGN else [],
      seed=SEED,seeds=list(SEEDS),model=REVISION,system=digest(SYSTEM),temperature=0.,top_p=1.,tokens=LIMIT)


def mark(which):return OUTPUT/(which+'.json')


def perform(which,physical):
    tic=monotonic();work,ix=jobs(which);spec=config(which);f=mark(which)
    print(utc(),which,len(work),'different requests',flush=True)
    if f.exists():
        assert read(f)['spec']==spec and read(f)['index']==ix
        return
    if physical is None:return
    assert not (OUT/'frozen.json').exists()
    MODEL_CACHE.mkdir(parents=True,exist_ok=True)
    with ExitStack()as stack:
        mutex=stack.enter_context((MODEL_CACHE/'run.lock').open('a+'))
        flock(mutex,LOCK_EX|LOCK_NB)
        # On ustc only physical RTX 3090 0/1 mapped to CUDA 2/3. Check again before reading weights.
        hardware(physical)
        engine=Model(MODEL_CACHE/'probabilities.sqlite',physical)
        stack.callback(engine.close)
        votes=dict(engine.run('review_'+which,list(work.values())))
        assert set(votes)==set(work)
        publish(f,dict(spec=spec,index=ix,values=votes,digest=digest(votes),
                 device=engine.device,utc=utc(),seconds=monotonic()-tic))


def grade(opinions):
    raw=np.asarray(opinions)
    assert raw.shape==(3,3)and np.all(np.isfinite(raw))and np.min(raw)>=0.
    aligned=np.stack([v[np.argsort(order)]for v,order in zip(raw,ROTATION,strict=True)])
    votes=aligned.argmax(1)
    ties=(aligned==aligned.max(1,keepdims=True)).sum(1)>1
    counts=np.bincount(votes[~ties],minlength=3)
    prediction=int(counts.argmax())if counts.max()>=2 else -1
    return prediction,aligned.mean(0),int(counts.max())


@lru_cache(2)
def ratings(which):
    todo,ix=jobs(which);doc=read(mark(which))
    assert doc['spec']==config(which)and doc['index']==ix
    votes=doc['values']
    assert set(votes)==set(todo)and doc['digest']==digest(votes)
    return {t:{k:grade([votes[v]for v in refs])for k,refs in cells.items()}for t,cells in ix.items()}


def details(which):
    for t,d in ratings(which).items():
        print(t,dict(Counter(STATES[which][j]if j>=0 else 'split'for j,p,v in d.values())),flush=True)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('which',choices=KINDS);p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args();perform(a.which,a.physical)
    if mark(a.which).exists():details(a.which)
