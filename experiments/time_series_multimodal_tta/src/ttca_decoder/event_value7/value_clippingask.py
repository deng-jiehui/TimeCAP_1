"""Open hypotheses first. Search terms are generated independently of the consumer of the results."""
from value_pairbrief import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,SPEC,
    write_file,eligible,prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,
    LOW,FIRST,SECOND,THIRD,STAGES,locate,partition,timeline,price,amounts,evaluate_actions,
    deliver,TOP,correct,MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,
    choose,forecast,SEAL,new_prior,train,weights,PAID,HIDDEN,MOVED,plan,SYSTEM,parse,
    REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,prepare,write,jobs_path,done_path,REVISION,LIMIT,clean)
from value_wordwire import LABEL,HOME,TOKEN,BLOCK,INVENTORY,side
import value_wordwire,value_pairbrief,value_casequestions,value_contrastbase,value_countertopic,re

ROOT=LABEL/'topics'
BACKEND=HOME/'topics'
BASE='news_editor'
WORD='news_editor_query'
DRAFT=ROOT/'drafts.json'
NEWS=('Search across all available public bulletin bodies, time-stamped news and public discussion, '
      'plus counts in archived American television closed captions. Broadcasts can be regional or '
      'national. Coverage varies. An occurrence is a mention, not proof. The index charges per expression. '
      'Use facts discussed BEFORE the forecast, not outcomes or later reported values.')
ANGLES=('Cover a direct, short-lived precursor to this outcome.',
        'Cover an upstream cause or indirect warning absent in an ordinary numerical series.',
        'Find a condition separating this outcome from a misleadingly similar false alarm.')
SUGGEST=('Draft ONE reusable search topic to check in past reports. A different analyst writes search '
         'keywords. It is free to draft a hypothesis. No need to prove that it happened or that the '
         'reports exist. Return just a short, specific English subject of 3 to 12 words. No dates, '
         'numbers, invented events, explanation, or multiple alternatives. You may instead output STOP.')
TERMS=('Write a search expression for this topic in the language used by news writers or speakers. '
       'The index counts occurrences of ANY supplied word, so use related, specific, observable words '
       'likely to appear if this topic is discussed. Each single word is searched independently. '
       'Return exactly four DISTINCT English words in lowercase separated by spaces. No phrases, '
       'numbers, Boolean operators or explanation. You may output STOP.')


def header(t,r):
    labels=SPEC[t]['classes']
    return [SPEC[t]['question'],'The current forecast favors '+labels[r['b']]+'. '
       'Search for evidence favoring '+labels[r['a']]+' instead.',ANGLES[r['aim']],NEWS]


def subject(raw,old=''):
    state,v=parse(raw)
    if state==REPEAT and old:return state,old
    if state!='ok'or not 3<=len(v.split())<=12 or re.search('[0-9]',v):return (
        'stop'if state=='stop'else 'invalid','')
    return 'ok',v


def names(raw,old=()):
    s=raw.strip().lower().strip('".\x60 ')
    if s=='stop':return 'stop',[]
    if s=='keep'and len(old):return REPEAT,list(old)
    if not re.fullmatch(r'[a-z][a-z \t,\n]*',s):return 'invalid',[]
    parts=re.split(r'[\s,]+',s)
    if len(parts)!=4 or len(set(parts))<4 or not all(TOKEN.fullmatch(v)for v in parts):
        return 'invalid',[]
    if set(parts).intersection(('or','and','stop','terms','search','query')):return 'invalid',[]
    return 'ok',parts


def initial():
    return {t:{i:{BASE:'\n'.join(header(t,r)+[SUGGEST])}for i,r in plan(t).items()}for t in TASKS}


def cfg(step):
    d=dict(source=sha(Path(__file__)),initial=sha(SEAL),seed=SEED,seeds=list(SEEDS),
       index=[sha(side(k))for k in INVENTORY],model=REVISION,temperature=0.,top_p=1.,limit=LIMIT,
       system=digest(SYSTEM),when=step,parents=[sha(Path(m.__file__))for m in (value_wordwire,
              value_pairbrief,value_casequestions,value_contrastbase,value_countertopic)])
    if step==WORD:d['topics']=sha(done_path(ROOT,BASE))
    return d


def run(step,c,fn,physical=None,only=False):
    q=prepare(ROOT,step,c,fn);f=jobs_path(ROOT,step)
    meta=read(f)
    print(utc(),step,meta['size'],meta['distinct'],meta['longest'],flush=True)
    if not only:return write(done_path(ROOT,step),f,q,c,physical)


def jobs(step):
    return initial if step==BASE else query_jobs


@lru_cache(1)
def subjects():
    a=run(BASE,cfg(BASE),initial)
    rows=[]
    for t in TASKS:
        for i,r in plan(t).items():
            v=a[t][i][BASE]
            status,q=subject(v)
            rows.append(dict(t=t,i=i,**r,proposed=v,topic=q,topic_status=status))
    return rows


def query_jobs():
    v={t:{}for t in TASKS}
    for r in subjects():
        if r['topic']:
            t=r['t']
            v[t][r['i']]={WORD:prompt(t,r,r['topic'])}
    return v


def prompt(t,r,topic,notes=()):
    return '\n'.join(header(t,r)+['Topic to search: '+topic,*notes,TERMS])


def manifest():
    return dict(cfg=cfg(WORD),parents=[sha(done_path(ROOT,k))for k in (BASE,WORD)])


@lru_cache(1)
def drafts():
    stamp=manifest()
    if not DRAFT.exists():
        a=run(WORD,cfg(WORD),query_jobs)
        m=[]
        for r in subjects():
            raw=a[r['t']].get(r['i'],{}).get(WORD,'')
            state,w=names(raw)if r['topic']else ('no_topic',[])
            m.append(r|dict(response=raw,words=w,word_status=state))
        publish(DRAFT,dict(data=m,stamp=stamp,table=table(DRAFT.with_suffix('.csv'),m),utc=utc()))
    d=read(DRAFT);assert d['stamp']==stamp and d['table']==sha(DRAFT.with_suffix('.csv'))
    return d['data']


def options():
    p=ArgumentParser(description=__doc__)
    p.add_argument('step',choices=('idea','words'))
    p.add_argument('action',choices=('prepare','compute','finish'))
    p.add_argument('--physical',type=int,choices=[0,1])
    v=p.parse_args()
    if v.action=='compute':assert v.physical is not None
    return v


if __name__=='__main__':
    a=options();key=BASE if a.step=='idea'else WORD
    if a.action=='finish':
        rows=subjects()if key==BASE else drafts()
        print(Counter(r['topic_status'if key==BASE else 'word_status']for r in rows))
    else:run(key,cfg(key),jobs(key),a.physical,a.action=='prepare')
