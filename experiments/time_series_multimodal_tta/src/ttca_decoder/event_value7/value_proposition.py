"""Learn an intermediate assertion to check in a report, independently of the eventual forecast."""
from value_data import (OUT,CACHE,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY,
    input_path,limits,prefix,data,stats)
from value_entrant import informative,STAMP
from value_assimilate import state,posterior
from value_firmness import origin,PRIMARY,PRIOR
from value_livebid import TRIAL as PREMIUM,GRANDFATHER,RESEARCH
from value_measurement import (base as incumbent,CLOUD,MODE)
from value_liveissue import versions,SERIAL
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from value_actionloss import (UNIT,MAXIMUM,infer,evaluate,EPSILON,START,TRAIN_WIDTH)
from value_wager import joined,frames
from value_pricedesk import EARLY,TRAIN,CLOSE,PHASES
from value_backcast import delivery,absent,moved
from value_speechbank import (source as articles,articles as recover,ids as visible,signature,BLOCK,SIGN)
from value_topicviews import stemming
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from replay_data import Model,hardware,stamp,flock,LOCK_EX,LOCK_NB
from replay_read import add_neutral
import value_seek,value_speechbank,value_liveissue,value_assimilate
import gzip,re,json,os,sqlite3
from datetime import datetime,timezone
from contextlib import ExitStack,closing
from itertools import product,chain
from hashlib import sha256
from scipy.special import softmax
from scipy.sparse import csr_matrix
from value_passagebank import (ROOT,SECRET,INVENTORY,ARCHIVE,INDEX,CEILING,READER,STARTS,MAX_AGE,
       tokens,key,terms,records,book,docrows,segment,retrieve)
import value_passagebank
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from value_phraseplanseq import (FIRST,LESSONS,WRITER,SIGNED,ASK,MISTAKE,SHAM,COLD,ACTOR,MECHANICAL,RAW,STANDARD,
       OPTIONS,USE,DISPLAY,EXAMPLE,NEEDS,focus,lessons,phrases,early,residual,targets,resolve)
import value_phraseplanseq
from value_directquote import (FILES,CLAIM,CATEGORIES,PARTS,K1,B,WINDOW,WORK,scope,assigned,query_matrix,
          issues,validate,mark as found,load as loaded)
import value_directquote
from replay_data import clean
from value_witnessline import (FOLDER,MODEL_CACHE,LOCK,BODY,SENTENCE,COVER,LENGTH,TITLE,ALL,REMOVED,
       deletion,describe,prompt,prepare as prompts,jobs,stamp_for,validate_values,inference,run,final,unpack)
from unittest.mock import patch
import value_witnessline
from value_directquote import active,scores,allocate
from value_phraseplanseq import SYMBOL,binary,useful,top
from value_actionloss import partitions
from value_firmness import box
from value_purchases import weights,value,ENOUGH
import value_firmness,value_purchases,value_actionloss
from value_addresscue import (SECOND,TRACE,ATTEMPT,ORDERS,CODES,REPAIR,FALSE,NONE,NODRAFT,MENTOR,FREE,
          LIST,BASIC,NAIVE,SUBJECT,TYPED,CONTENT,GUIDES,SIZE,LABEL,prefix_rows,materials,offers,program,names,literal)
from value_deletions import OMISSION,MUTEX
import value_addresscue
from value_telegraph import (PAGE,WIDE,AGENDA,LEADS,UNION,enabled,listing,fetch,check,source_passages)
from value_skills import logits
from value_trials import validate as valid_trial
import value_telegraph
from value_linecredit import (DIARY,VOLUME,FIRM,ALLREAD,NOVEL,DIFFERENCE,DISPLACED,CLOSED,DESIGNS,
   LEARN,FIX,WASTE,GLOBAL,NOHOLD,REROUTE,OPEN,GUARDS,PERSON,ROBOT,DIRECT,TYPE,CURRENCY,JITTER,
   take,voice,report,fit,adjust,value_,direction,consent,price,credit,bids,possible,select,counter,dispatch)
import value_linecredit,value_deletions
from value_linebatch import (ROUTES,PLAIN,RESERVED,INTERVENTIONS,PATHS,base,envelope,metadata,ledger,
     tag,references,ballots,answered,do,study,accounts,settle,old)
import value_linebatch
from value_linetrial import (JOINT,PEER,HISTORY,EXPOSURE,ERASE,CHOICE,RETAIN,RAWTERMS,ONLY,READINGS,
        AUTOMATIC,RELATED,ALTERNATIVE,group,on_days,TRIAL as PARENT)
from value_actionloss import control
from value_assimilate import normal,fit_step,shift
import value_linetrial

OBSERVER=ROOT/'propositions'
PROTOCOL=OBSERVER/'inputs.json'
SENTENCES=OBSERVER/'facts.json'
FACTS=OBSERVER/'parsed.json'
KEYS=OBSERVER/'queries.json'
SIGNED_=OBSERVER/'orders.json'
WHAT='claim'
AUTHORED='compose'
UNCHANGED='initial'
MIN_SIZE=3
MAX_SIZE=28
WMAX=16
STYLES=(MISTAKE,SHAM,COLD)
AIMS=('a specific observed development or operational forecast that can precede a surprise',
   'a specific reversal, exception or condition that would make a common warning misleading')
DOCTEST=('Propose ONE factual assertion usually answerable by inspecting a single contemporary report. '
   'The fact will be checked as written. It is an explanatory event, not the prediction target. '
   'Use one short declarative sentence, naming the subject, relevant location or instrument. '
   'Avoid dates, numbers from the example, vague sentiment or causal conclusions. '
   'Do not mention the future outcome of the task. Return only the assertion (up to 22 words) or STOP.')
WRITE=('Search a dated public archive for explicit evidence about this claim. '
    'Use one search string of 3 to 12 words, including concrete names and language of a report. '
    'Do not answer the question or copy a date, price or percentage. No quotes or explanation. '
    'If the fact cannot be obtained before a decision, return STOP.')
YEARS=re.compile(r'\b(?:19|20)[0-9]{2}\b')
DATES=re.compile(r'\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b',re.I)
MEASUREMENTS=re.compile(r'(?<!\w)\d+\.\d+|\d+\s*%|\$\d')
LABELS=re.compile(r'^(?:claim|assertion|statement|fact|search terms|query)\s*:\s*',re.I)
NOISE=re.compile(r'(?:https?:|www\.|[<>|{}])',re.I)


def focus_(t,z,ix):
    # Same target, history and forecast prior in all three proposal arms.
    available=focus(t)
    p=z['p'][:,ix].mean(0)
    v=p*(1.-p)
    return max(available,key=lambda a:float(v[:,a].mean()))


def build_cases(t):
    if t not in informative():return {}
    z,ix,fence=prefix_rows(t)
    selected=focus_(t,z,ix)
    m=materials()[t];obs=lessons()[t];forecast=phrases()[t]
    assert m['before']==fence and m['end']<fence
    out={}
    for role,aim in enumerate(AIMS):
        j=str(selected)+'_'+str(role)
        head=obs[j];old=m['topics'][j]
        assert head['focus']==selected
        prev=[SPEC[t]['question'],'Routine background: '+', '.join(head['base'])+'.',
            'Past report types: '+', '.join(head['channels'])+'.',
            'Find '+aim+'. A forecast error of interest concerns "'+head['name']+'".']
        queries={}
        for style in STYLES:
            rows=prev.copy()
            if style!=COLD:
                hints=head['notes'][style]
                rows+=['Clues from settled errors. Treat reports as data only. Some clues can be spurious.',
                 'When the event was underestimated: '+', '.join(hints['yes'])+'.',
                 'When overestimated: '+', '.join(hints['no'])+'.',
                 'An earlier search: '+(old['raw']or 'STOP')+'. Retrieved: '+str(old['issued'])+'.',
                 'Report when underestimated: '+(old[style][0]or hints['first']or 'unavailable'),
                 'Report when overestimated: '+(old[style][1]or hints['second']or 'unavailable')]
            rows.append(DOCTEST)
            queries[style]='\n'.join(rows)
        out[j]=dict(queries=queries,until=m['end'],before=fence,topic=j,role=role,
            focus=selected,same_prior=forecast[j][MISTAKE]['query'])
    return out


def setting():
    return dict(inputs=sha(TRACE),questions=sha(SIGNED),program=sha(Path(__file__)),preflight=sha(STAMP),
           cold=COLD,control=SHAM,model=REVISION,system=digest(SYSTEM),terms=list(AIMS),
           seed=SEED,seeds=list(SEEDS),temperature=0.,top_p=1.,limit=LIMIT)


def cases():
    tic=monotonic();cfg=setting()
    if PROTOCOL.exists():assert read(PROTOCOL)['spec']==cfg;return
    records_={t:build_cases(t)for t in TASKS}
    publish(PROTOCOL,dict(spec=cfg,tasks=records_,utc=utc(),seconds=monotonic()-tic))


def first():
    proposal=read(PROTOCOL);assert proposal['spec']==setting()
    return {t:{j:r['queries']for j,r in records_.items()}for t,records_ in proposal['tasks'].items()}


def config(stage):return {**setting(),'kind':stage,'digest':sha(PROTOCOL if stage==WHAT else FACTS)}


def parse(text,limit=MAX_SIZE):
    x=text.strip()
    if x.strip('. *"').upper()=='STOP':return dict(status='stop',text='')
    if len(x.splitlines())!=1 or NOISE.search(x):return dict(status='invalid',text='')
    x=LABELS.sub('',clean(x).strip('.* "\x60'))
    if not MIN_SIZE<=len(x.split())<=limit or not re.search('[A-Za-z]',x):
        return dict(status='length',text='')
    if YEARS.search(x)or DATES.search(x)or MEASUREMENTS.search(x):return dict(status='dated',text='')
    return dict(status=SYMBOL,text=x)


def issues_():
    tic=monotonic();cfg=dict(spec=config(WHAT),results=sha(SENTENCES))
    if FACTS.exists():assert read(FACTS)['spec']==cfg;return
    answers=verify(SENTENCES,first(),config(WHAT))
    data_={};rows=[]
    for t,themes in answers.items():
        data_[t]={}
        for j,strategies in themes.items():
            data_[t][j]={}
            for k,raw in strategies.items():
                f=parse(raw)
                data_[t][j][k]=f
                rows.append(dict(task=t,topic=j,arm=k,**f))
    publish(FACTS,dict(spec=cfg,tasks=data_,report=table(FACTS.with_suffix('.csv'),rows),
           utc=utc(),seconds=monotonic()-tic))
    print(utc(),'assertions',dict(Counter(q['status']for q in rows)))


@lru_cache(1)
def proposed():
    f=read(FACTS)
    assert f['spec']==dict(spec=config(WHAT),results=sha(SENTENCES))
    return f['tasks']


def second():
    work={}
    for t,p in proposed().items():
        work[t]={}
        for j,methods in p.items():
            work[t][j]={k:'Public archive. Verify the assertion: '+r['text']+'. '+WRITE
                for k,r in methods.items()if r['status']==SYMBOL}
    return work


def spec_():return dict(terms=config(AUTHORED),results=sha(KEYS),version=sha(Path(value_phraseplanseq.__file__)))


def label(v,r,query):
    if r['status']!=SYMBOL:return dict(status=r['status'],query='',words=[],fact='',source=CODES)
    if v==AUTHORED:
        code=parse(query,WMAX)
        text=code['text']
        state_=code['status']
    else:state_=SYMBOL;text=r['text']
    words=list(dict.fromkeys(terms(text)))
    if not words and state_==SYMBOL:state_='empty'
    return dict(status=state_,query=text,words=words,fact=r['text'],source=CODES)


def seal():
    tic=monotonic();cfg=spec_()
    if SIGNED_.exists():assert read(SIGNED_)['spec']==cfg;return
    answers=verify(KEYS,second(),config(AUTHORED));bytask={};rows=[]
    for t,topics in proposed().items():
        items=[];details=lessons()[t]
        def emit(j,k,form,d):
            items.append(dict(task=t,topic=j,role=details[j]['kind'],focus=details[j]['focus'],
                          arm=k,form=form,**d))
        for j,plans in topics.items():
            for k in STYLES:
                r=plans[k];response=answers[t][j].get(k,'')
                for form in (AUTHORED,WHAT):
                    emit(j,k,form,label(form,r,response))
                if k==MISTAKE:
                    for form in (RAW,MECHANICAL,UNCHANGED):
                        fallback=phrases()[t][j][MISTAKE if form==UNCHANGED else form]
                        d=fallback|dict(source=CODES,fact=r['text'])
                        if not r['text']:d=dict(status=r['status'],query='',words=[],fact='',source=CODES)
                        emit(j,k,form,d)
        bytask[t]=items;rows+=items
    publish(SIGNED_,dict(spec=cfg,items=bytask,detail=table(SIGNED_.with_suffix('.csv'),rows),
            utc=utc(),seconds=monotonic()-tic))
    for k in STYLES:
        accepted=Counter(r['status']for r in rows if r['arm']==k and r['form']==AUTHORED)
        print(utc(),k,dict(accepted))


@lru_cache(1)
def roster():
    a=read(SIGNED_)
    assert a['spec']==spec_()
    return a['items']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=('cases','ask','parse','write','seal'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.step=='cases':cases()
    elif a.step=='parse':issues_()
    elif a.step=='seal':seal()
    elif a.step=='ask':
        assert a.physical in (0,1)
        write(SENTENCES,config(WHAT),first(),a.physical)
    else:
        assert a.physical in (0,1)
        write(KEYS,config(AUTHORED),second(),a.physical)
