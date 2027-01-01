"""Let the writer ratify or decline the exact observation offered after a free directory search.

The writer can change to a returned measurement explicitly. A rephrasing that contains an unknown
identifier or unsupported field is not converted to the nearest valid observation.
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
from value_attest import (OUTPUT,ALIGN,CONTENT,KINDS,ROTATION,STATES,description,
         identity,mark as assessed,grade,ratings)
import value_attest
from value_purchases import EQUALIZATION
from value_releaseunit import (UNITARY,REPEAT,VERSIONS,PHYSICAL,ANY,REAL,TRUST,BOUND,share,
    replicate,utility,commitments,reachable,forecast_price,relevant,compliant,find,screen,apply,certify)
import value_releaseunit
from value_releaseaudit import TRIAL as PRECHECK
import value_releaseaudit

VAULT_=OUTPUT/'ratification'
DRAFT=VAULT_/'orders.json'
PROOF=VAULT_/'confirmed.json'
METHOD='ratify'
RANKS=3


def alias(card):
    return card['issuer']+' :: '+card['field']


def recover(output,book,indices):
    def text(x):
        return re.sub(r'\s*::\s*','::',' '.join(x.strip().split())).lower()
    choices={text(alias(book[j])):int(j)for j in indices}
    assert len(choices)==len(indices)
    word=text(output)
    if word.strip('.`"\'')=='stop':return 'stop',-1
    if word not in choices:return 'invalid',-1
    return 'confirmed',choices[word]


def brief(t,c,item):
    source=cards(t)
    choices=[]
    for j in item['matched'][:RANKS]:
        d=source[j]
        info=' '.join(s for s in (d['source'],d['subject'],value_attest.RECEIPT[d['source']])if s)
        choices.append(info+'\n'+alias(d))
    return '\n'.join((context(t,c),'Earlier search: '+item['text'],
        'The search engine offers these exact records, with no current observations revealed:',
        *choices,
        'Choose ONE directly useful measurement from these returns, or decline. You may refine the request '
        'to a related available field ONLY if it serves the same prediction purpose. Do not silently change '
        'the subject or instrument. A word count conveys topic prominence, not the measured amount. '
        'Reject boilerplate and unrelated returns. Quote one available line in full, including issuer :: field '
        'exactly as written, without quotes or explanation. If nothing fits, write STOP.'))


def choices(t):
    for phase in EFFECTS:
        for c,role in questions(t):
            batch=routes(phase)['entries'][t][ref(c,role)]
            for style,kind in product(STYLES,INK):
                v=batch[style][kind]
                tag='/'.join((phase,style,kind,ref(c,role)))
                yield tag,c,phase,style,kind,role,v


@lru_cache(1)
def prompts():
    work={t:{}for t in TASKS}
    for t in TASKS:
        for tag,c,_,_,_,_,v in choices(t):
            if not v['matched']:continue
            work[t][tag]={METHOD:brief(t,c,v)}
    return work


def config():
    return dict(program=sha(Path(__file__)),sources=[sha(located(q))for q in EFFECTS],top=RANKS,
           model=REVISION,system=digest(SYSTEM),seed=SEED,seeds=list(SEEDS),temperature=0.,top_p=1.,tokens=LIMIT,
           code=[sha(Path(m.__file__))for m in (value_seek,value_editor,value_attest,value_regional,value_regionindex)])


def bind(raw_):
    plans={};summaries=[]
    for t in TASKS:
        plans[t]={};book=cards(t)
        for tag,c,phase,style,kind,role,v in choices(t):
            if not v['matched']:
                status,idx=v['status']if v['status']!='search'else 'no_hits',-1
            else:status,idx=recover(raw_[t][tag][METHOD],book,v['matched'][:RANKS])
            assert idx<0 or idx in v['matched']
            row=dict(task=t,phase=phase,writer=style,request=kind,intent=role,category=c,
                    status=status,field=idx,top=v['index'],changed=bool(idx>=0 and v['index']!=idx))
            plans[t][tag]=idx
            summaries.append(row)
    return plans,summaries


def run(physical):
    work=prompts()
    tic=monotonic()
    print(utc(),len(request(work)[0]),'requests',flush=True)
    if physical is None:return
    write(DRAFT,config(),work,physical)
    if PROOF.exists():
        ratified()
        return
    result_,summary=bind(verify(DRAFT,work,config()))
    publish(PROOF,dict(spec=config(),raw=sha(DRAFT),plans=result_,table=table(PROOF.with_suffix('.csv'),summary),
          utc=utc(),seconds=monotonic()-tic))
    print(utc(),dict(Counter(r['status']for r in summary)),sum(r['changed']for r in summary))


@lru_cache(1)
def ratified():
    x=read(PROOF)
    assert x['spec']==config()and x['raw']==sha(DRAFT)and x['table']==sha(PROOF.with_suffix('.csv'))
    assert x['plans']==bind(verify(DRAFT,prompts(),config()))[0]
    return x['plans']


@lru_cache(180)
def offers(t,phase=PHASE2,style=SELF,word='both'):
    data_=ratified()[t];k=len(SPEC[t]['classes'])
    forms=INK if word=='both'else (word,)
    out=[]
    for c,role in questions(t):
        row=[]
        for form in forms:
            j=data_['/'.join((phase,style,form,ref(c,role)))]
            row.append(-1 if j<0 else j*k+c)
        out.append(row)
    return np.asarray(out,dtype=int).reshape(-1,len(forms))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--physical',type=int,choices=(0,1))
    run(p.parse_args().physical)
