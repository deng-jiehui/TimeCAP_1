"""Revise an open search after observing the receipts and errors of a previous chronological block."""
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

SECOND=ROOT/'address'
TRACE=SECOND/'receipts.json'
ATTEMPT=SECOND/'rewrite.json'
ORDERS=SECOND/'signed.json'
CODES='ANY'
REPAIR='repair'
FALSE='misled'
NONE='unpriced'
NODRAFT='catalog'
MENTOR=(REPAIR,FALSE,NONE,NODRAFT)
FREE='unbound'
LIST='indexed'
BASIC='question'
NAIVE='unchanged'
SUBJECT='subjects'
TYPED='typed'
CONTENT='anchor'
GUIDES=(*MENTOR,FREE,LIST,BASIC,NAIVE,SUBJECT,TYPED,CONTENT)
SIZE=46
LABEL=19
INSTRUCT=('Return ONE line in the form <outlet> | <words>. Replace outlet by ANY or a code in '
    'square brackets above (without brackets). Pick the most relevant report. Use 2 to 10 free search words '
    'as they appear in report text, no date, explanation, measurement or guesses. A named outlet limits '
    'the search to that source. If no timely information is likely to help, reply STOP.')


def prefix_rows(t):
    z=state(t,TRAIN)
    before=int(state(t,CLOSE)['times'].min())
    all_=np.flatnonzero(z['end']<before)
    fence=int(z['times'][all_[len(all_)*START//TRAIN_WIDTH]])
    ix=all_[z['end'][all_]<fence]
    assert len(ix)>0 and z['end'][ix].max()<fence
    assert np.all(np.diff(all_)==1)
    return z,ix,fence


def clip(s,n=LABEL):return ' '.join(clean(s).split()[:n])


def names(channel,issuer):
    return (str(channel),str(channel)+'/'+str(issuer))


def catalogue(t,z,ids):
    source=articles()
    entries=defaultdict(list)
    for i in ids:
        for k in docrows(t,z['ix'][i]):
            assert source['time'][k]<z['times'][i]
            a,b=names(source['channel'][k],source['publisher'][k])
            entries[a].append((int(i),int(k),b))
    code={}
    for a,rows in sorted(entries.items()):
        sub=sorted({r[2]for r in rows})
        for k in [a]+(sub if len(sub)>1 else []):
            data_=[r for r in rows if k==a or r[2]==k]
            count=len(set(u for u,j,b in data_))
            latest=max((j for u,j,b in data_),key=lambda j:source['time'][j])
            title,text=records()[latest]
            code[k]=dict(title=clip(title),example=clip(text),n=count)
    assert CODES not in code and len({k.lower()for k in code})==len(code)
    return code


def signal(t,plans,r,z,ix,role,run):
    j=next(j for j,plan in enumerate(plans)if plan['arm']==MISTAKE and plan['topic']==role)
    seg=run['segment'][ix,j];d=run['document'][ix,j];order=articles()
    accepted=np.flatnonzero(d>=0)
    visits=Counter(str(order['channel'][u])for u in d if u>=0)
    match=run['matched'][ix,j]
    original=plans[j]
    assert original['focus']==r['focus']
    detail=dict(status=original['status'],words=original['words'],raw=original['query'],
        issued=dict(visits),n=len(ix),hit=int(len(accepted)),entire=int(sum((d>=0)&(match==len(original['words'])))))
    y=targets(t,z,ix)
    p=z['p'][:,ix,r['focus']].mean(0)
    # Preserve the same search, channel history, two polarities and exposure count in the feedback control.
    for kind in (MISTAKE,SHAM):
        dif=residual(p,y==r['focus'],kind)
        samples=[]
        for sign in (1,-1):
            q=accepted[dif[accepted]*sign>0.]
            if not len(q):samples.append('');continue
            j=q[(sign*dif[q]).argmax()]
            label=order['channel'][d[j]]
            samples.append(str(label)+' — '+clip(segment(seg[j]),SIZE))
        detail[kind]=samples
    return detail


def trace(t):
    if t not in informative():return dict(codes={},topics={})
    z,ix,fence=prefix_rows(t)
    plans,run=loaded(t,TRAIN)
    code=catalogue(t,z,ix)
    detail={k:signal(t,plans,r,z,ix,k,run)for k,r in lessons()[t].items()}
    return dict(codes=code,topics=detail,end=int(max(z['end'][ix])),before=fence,n=len(ix))


def params():
    return dict(source=sha(found(TRAIN)),spec=sha(SIGNED),inputs=sha(SETUP),
          program=sha(Path(__file__)),prefix=START,parts=TRAIN_WIDTH,training=TRAIN,seed=SEED,seeds=list(SEEDS),
          readers=[sha(Path(m.__file__))for m in (value_phraseplanseq,value_directquote,value_passagebank)])


def draft():
    tic=monotonic();cfg=params()
    if TRACE.exists():assert read(TRACE)['spec']==cfg;return
    traces={t:trace(t)for t in TASKS}
    publish(TRACE,dict(spec=cfg,items=traces,utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def materials():
    a=read(TRACE);assert a['spec']==params()
    return a['items']


def question(t,note,row,record,condition):
    lead=[SPEC[t]['question'],'Routine inputs: '+', '.join(row['base'])+'.',
       'Investigate "'+row['name']+'". Aim: '+row['goal']+'.',
       'Historical outlets and availability in '+str(note['n'])+' decisions, with one past title and phrase each.']
    for k,w_ in note['codes'].items():
        lead.append('['+k+'] '+str(w_['n'])+' times. '+w_['title']+' — '+w_['example'])
    if condition!=NODRAFT:
        lead+=['Earlier draft: '+(record['raw']or 'STOP')+'. Effective terms: '+', '.join(record['words'])+'.',
           'Historical hits by product: '+str(record['issued'])+'. All terms present: '+
           str(record['entire'])+' of '+str(record['hit'])+'. You can change the topic, outlet and wording.']
    if condition in (REPAIR,FALSE):
        mode=MISTAKE if condition==REPAIR else SHAM
        a=row['notes'][mode]
        lead+=['Clues from prior forecast errors (may be misleading).',
           'Underestimated outcome: '+', '.join(a['yes'])+'. Old hit when underestimated: '+
            (record[mode][0]or 'none'),
           'Overestimated outcome: '+', '.join(a['no'])+'. Old hit when overestimated: '+
            (record[mode][1]or 'none')]
    return '\n'.join(lead+[INSTRUCT])


def scenarios():
    return {t:{j:{v:question(t,m,r,m['topics'][j],v)for v in MENTOR}for j,r in lessons()[t].items()}
       for t,m in materials().items()}


def signature_():
    return dict(history=sha(TRACE),code=sha(Path(__file__)),writer=sha(Path(value_seek.__file__)),
         model=REVISION,temperature=0.,top_p=1.,tokens=LIMIT,system=digest(SYSTEM),seed=SEED,seeds=list(SEEDS))


def interpret(raw,codes):
    text=raw.strip()
    bad=dict(status='invalid',source=CODES,query='',words=[])
    if text.strip(' .*'+'\x60').upper()=='STOP':return bad|dict(status='stop')
    if text.count('|')!=1 or len(text.splitlines())!=1:return bad
    name,query=text.split('|')
    permitted={v.lower():v for v in [CODES,*codes]}
    outlet=permitted.get(name.strip(' []'+'\x60').lower())
    if outlet is None:return bad
    status,a,b=resolve(query)
    if status!=SYMBOL or not b:return bad
    return dict(status=status,source=outlet,query=a,words=b)


def literal(query,codes):
    # Accept only a literal, unambiguous code or registered issuer. Abbreviated ICAO suffix requires
    # an explicit product name. Codes come entirely from the initial time slice, not a task lookup.
    known=defaultdict(list)
    for k in codes:
        main,_,publisher=k.partition('/')
        known[main.lower()].append(k)
    terms_=set(re.findall(r'[a-z0-9]+',query.lower()))
    chosen=[a for a in known if a in terms_]
    if len(chosen)!=1:return CODES
    a=chosen[0];parent=next(k for k in known[a]if '/'not in k)
    candidates=[]
    for k in known[a]:
        if '/' not in k:continue
        s=k.split('/',1)[1].lower()
        if s in terms_ or (len(s)==4 and s.startswith('k')and s[1:]in terms_):candidates.append(k)
    return candidates[0]if len(candidates)==1 else parent


def extensions(answers,base,codes):
    proposals={k:interpret(v,codes)for k,v in answers.items()}
    p=proposals[REPAIR]
    def bind(target):
        if p['status']!=SYMBOL:return p.copy()
        return base[target]|dict(source=p['source'])
    proposals.update({FREE:p|dict(source=CODES),LIST:bind(MECHANICAL),BASIC:bind(RAW),NAIVE:bind(MISTAKE),
             SUBJECT:bind(STANDARD),TYPED:base[MISTAKE]|dict(source=literal(base[MISTAKE]['query'],codes))})
    # Empty-body query is a separate control. It deliberately receives only the latest lead at the outlet.
    proposals[CONTENT]=p|dict(words=[],query='')
    assert list(proposals)==list(GUIDES)
    return proposals


def spec():
    return dict(program=signature_(),answers=sha(ATTEMPT))


def sign():
    f=ORDERS;tic=monotonic();cfg=spec()
    if f.exists():assert read(f)['spec']==cfg;return
    a=verify(ATTEMPT,scenarios(),signature_());lines=[];set_={}
    for t,m in materials().items():
        set_[t]={}
        for j,r in lessons()[t].items():
            items=extensions({k:a[t][j][k]for k in MENTOR},phrases()[t][j],m['codes'])
            set_[t][j]=items
            for k,s in items.items():lines.append(dict(task=t,topic=j,arm=k,**s))
    publish(f,dict(spec=cfg,items=set_,report=table(f.with_suffix('.csv'),lines),utc=utc(),seconds=monotonic()-tic))
    for k in GUIDES:print(k,Counter((r['status'],r['source'].split('/')[0])for r in lines if r['arm']==k))


@lru_cache(1)
def offers():
    a=read(ORDERS)
    assert a['spec']==spec()
    return a['items']


def program(t):
    return [dict(task=t,topic=j,role=r['kind'],focus=r['focus'],arm=k,**offers()[t][j][k])
         for j,r in lessons()[t].items()for k in GUIDES]


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=('draft','write','sign'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.action=='draft':draft()
    elif a.action=='sign':sign()
    else:
        assert a.physical in (0,1)
        write(ATTEMPT,signature_(),scenarios(),a.physical)
