"""First-stage agency from state-matched successes and mistakes in the original chronological prefix."""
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

FIRST=ROOT/'composition'
LESSONS=FIRST/'prefix.json'
WRITER=FIRST/'phrases.json'
SIGNED=FIRST/'accepted.json'
ASK='question'
MISTAKE='error'
SHAM='placebo'
COLD='blind'
ACTOR=(MISTAKE,SHAM,COLD)
MECHANICAL='history'
RAW='raw'
STANDARD='standard'
OPTIONS=(*ACTOR,MECHANICAL,RAW,STANDARD)
USE=8
DISPLAY=12
EXAMPLE=26
NAMES=3
EQUAL=1.e-12
KEYWORDS=('You can purchase one report. Compose one search string of 3 to 12 words as used in actual reports. '
     'Return only your search terms, no field names, quotes, dates or comments. No measurements or guesses. '
     'If no plausible timely report would change the decision, return STOP.')
NEEDS=('find an explicit statement about this outcome during the forecast interval',
       'find a concrete reason an apparent signal of this outcome might be misleading',
       'find the earliest timed development which could tip this decision')
GUILT=('These are approximate historical excess-error signals after matching the prior forecast. '
       'Consider whether the clues can apply in the next prediction interval. Ignore incidental terms.')


def focus(t):
    k=len(SPEC[t]['classes'])
    return [1]if k==2 else list(range(k))


def early(t):
    z=state(t,EARLY);time0=min(state(t,TRAIN)['times'])
    ix=np.flatnonzero(z['end']<time0)
    assert len(ix) and np.all(z['ix'][ix]<limits(t)[0])
    assert z['end'][ix].max()<time0
    return z,ix


def targets(t,z,ix):
    if t not in informative():return np.zeros(0,int)
    y=prefix(input_path(t),'train_y',limits(t)[0]).ravel()
    return y[z['ix'][ix]].astype(int)


def binary(t,z,ix):
    # Binary occurrence per forecast opportunity. Normalization and corpus frequencies use only this prefix.
    db=book();log=articles()
    occurrence=[];row=[];ident=[];freq=Counter();headings=Counter()
    for k,i in enumerate(z['ix'][ix]):
        valid=docrows(t,i)
        assert np.all(log['time'][valid]<z['times'][ix[k]])
        for j in valid:
            a,b=db['begin'][j:j+2]
            occurrence.extend(range(a,b));row.extend([k]*(b-a));ident.extend([j]*(b-a))
            freq[log['channel'][j]]+=1
            headings[log['publisher'][j]]+=1
    ii=np.asarray(occurrence,int);width=len(db['col'])
    if not len(ii):return csr_matrix((len(ix),width)),ii,np.zeros(0,int),[]
    group=csr_matrix((np.ones(len(ii)),(row,np.arange(len(ii)))),shape=(len(ix),len(ii)))
    m=group@db['mat'][ii]
    m.data[:]=1.
    authors=sorted(headings,key=lambda w:(-headings[w],w))[:NAMES]
    return m,ii,np.array(row),list(sorted(str(w)for w in freq))


def residual(p,y,tag):
    r=y.astype(float)-p
    if tag==SHAM:
        # Same marginal outcomes and examples by clock but held apart from the actual assignment.
        r=np.roll(r,max(1,len(r)//2))
    return r


def useful(m,delta):
    n=m.shape[0]
    count=np.asarray(m.sum(0)).ravel()
    score=(m.T@(delta-delta.mean()))/np.sqrt(1.+count*(n-count)/n)
    valid=(count>=USE)&(count<=n-USE)
    return np.where(valid,score,0.)


def top(score,polarity):
    words=book()['vocabulary']
    ids=np.flatnonzero(score*polarity>0)
    chosen=sorted(ids,key=lambda j:(-polarity*score[j],str(words[j])))[:DISPLAY]
    return [str(words[j])for j in chosen],chosen


def glimpse(score,candidates,frags,who,signal,direction):
    if not candidates:return ''
    impact=book()['mat'][frags][:,candidates]
    impact.data[:]=1
    gain=np.asarray(impact@(direction*score[candidates])).ravel()
    # A historical snippet must show the high-residual case, even in a displaced feedback arm.
    gain*=np.maximum(0.,direction*signal[who])
    return ' '.join(segment(frags[gain.argmax()]).split()[:EXAMPLE])if gain.max()>0. else ''


def one(t):
    if t not in informative():return {}
    z,ix=early(t);y=targets(t,z,ix)
    p=z['p'][:,ix].mean(0);m,row,who,channels=binary(t,z,ix)
    assert len(y)==len(p)
    labels=SPEC[t]['classes']
    facts={}
    for a in focus(t):
        notes={}
        for k in (MISTAKE,SHAM):
            r=residual(p[:,a],y==a,k)
            horizon=len(r)//2
            pieces=[useful(m[:horizon],r[:horizon]),useful(m[horizon:],r[horizon:])]
            score=useful(m,r)
            # Constant and rare words carry no price; reject a reversal between chronological periods.
            score=np.where(pieces[0]*pieces[1]>0.,score,0.)
            pos,u=top(score,1);neg,v=top(score,-1)
            notes[k]=dict(yes=pos,no=neg,first=glimpse(score,u,row,who,r,1),
                         second=glimpse(score,v,row,who,r,-1))
        for j,goal in enumerate(NEEDS):
            topic=dict(focus=a,goal=goal,kind=j,notes=notes,n=len(ix),until=int(max(z['end'][ix])),
                     name=labels[a],channels=channels,base=list(data(t)['fields'].tolist()))
            facts[str(a)+'_'+str(j)]=topic
    return facts


def settings():
    return dict(source=sha(INVENTORY),script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),preflight=sha(STAMP),
           archive=sha(SIGN),basis=sha(SETUP),history=EARLY,method=list(OPTIONS),limit=DISPLAY,
           aims=list(NEEDS),cutoff=USE)


def prepare():
    tic=monotonic();cfg=settings()
    if LESSONS.exists():assert read(LESSONS)['spec']==cfg;return
    out={}
    for t in TASKS:
        out[t]=one(t)
        print(utc(),t,len(out[t]),round(monotonic()-tic,1),flush=True)
    publish(LESSONS,dict(spec=cfg,items=out,seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def lessons():
    x=read(LESSONS)
    assert x['spec']==settings()
    return x['items']


def instruction(t,r,policy):
    start=[SPEC[t]['question'],'Routine observations: '+', '.join(r['base'])+'.',
        'Past archives include: '+', '.join(r['channels'])+'.',
        'Investigate the outcome "'+r['name']+'". Your aim: '+r['goal']+'.']
    if policy!=COLD:
        a=r['notes'][policy]
        start+=[GUILT,'Often missed: '+', '.join(a['yes'])+'. Historical example: '+a['first'],
            'Overestimated: '+', '.join(a['no'])+'. Historical example: '+a['second']]
    return '\n'.join(start+[KEYWORDS])


def jobs():
    return {t:{j:{k:instruction(t,r,k)for k in ACTOR}for j,r in group.items()}for t,group in lessons().items()}


def cfg():
    return dict(offers=sha(LESSONS),algorithm=sha(Path(__file__)),model=REVISION,temperature=0.,top_p=1.,
             limit=LIMIT,system=digest(SYSTEM),writer=sha(Path(value_seek.__file__)),seed=SEED,seeds=list(SEEDS))


def resolve(text):
    status,words=w.decode(text)
    if status!=SYMBOL:return status,words,[]
    raw=list(dict.fromkeys(terms(words)))
    if not raw:return 'empty',words,[]
    return status,words,raw


SYMBOL='search'


def construct(t,j,r,answers):
    entry={}
    for k in ACTOR:
        code,query,words=resolve(answers[k])
        entry[k]=dict(status=code,query=query,words=words)
    a=r['notes'][MISTAKE]
    words=a['yes'][:USE]if r['kind']==0 else a['no'][:USE]if r['kind']==1 else [
        x for pair in zip(a['yes'][:USE//2],a['no'][:USE//2])for x in pair]
    entry[MECHANICAL]=dict(status=SYMBOL if words else 'empty',query=' '.join(words),words=words)
    question=SPEC[t]['question']
    for k,txt in [(RAW,question),(STANDARD,question+' '+r['name']+' '+r['goal'])]:
        unique=list(dict.fromkeys(terms(txt)))
        entry[k]=dict(status=SYMBOL if unique else 'empty',query=txt,words=unique)
    return entry


def assemble():
    init=monotonic()
    settings_=dict(plan=cfg(),replies=sha(WRITER))
    if SIGNED.exists():assert read(SIGNED)['spec']==settings_;return
    written=verify(WRITER,jobs(),cfg())
    results={};lines=[]
    for t,p in lessons().items():
        results[t]={}
        for j,r in p.items():
            a=construct(t,j,r,written[t][j]);results[t][j]=a
            for k,row in a.items():lines.append(dict(task=t,item=j,method=k,**row))
    publish(SIGNED,dict(spec=settings_,items=results,report=table(SIGNED.with_suffix('.csv'),lines),
                   utc=utc(),seconds=monotonic()-init))
    for k in OPTIONS:print(k,dict(Counter(r['status']for r in lines if r['method']==k)))


@lru_cache(1)
def phrases():
    x=read(SIGNED);assert x['spec']==dict(plan=cfg(),replies=sha(WRITER))
    return x['items']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=('first','ask','sign'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.mode=='first':prepare()
    elif a.mode=='ask':
        assert a.physical is not None
        write(WRITER,cfg(),jobs(),a.physical)
    else:assemble()
