"""Generate free requests for a falsifiable external consequence and for observable retrieval cues."""
from value_casebooks import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,address)
import value_caseweather
from value_singletest import (combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,possible,
    pay,amounts,price,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,DELAY as LATE,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick)
from value_countertopic import write,request,REVISION,SYSTEM,LIMIT
from value_incrementask import storage,vi,META,signature
from itertools import permutations
import value_casebooks,value_countertopic,value_incrementask,value_singletest,re

TOPIC='subject'
TEXT='phrase'
FIRST='initial'
PAID='trained'
HIDDEN='hidden'
MOVED='misplaced'
ROUND=DESK/'proposal'
RANGE=3
MOTIVE=('Find direct support or a close proxy for the favored outcome.',
        'Seek a less obvious but defensible related mechanism.',
        'Identify what would separate this outcome from a similar-looking false alarm.')
ASK=('Name a specific observable consequence to check in older, settled cases. Make this a short natural '
     'English search about one subsequent fact, not advice, a calculation or a yes/no answer. '
     'It need not be worded like the examples. Return 2 to 16 words only or STOP if no defensible test.')
FIND=('Write a free English search string for observable conditions BEFORE the consequence. Include one '
      'source or entity and concrete indicators that could identify comparable situations. No outcomes, '
      'explanations, fabricated facts or list numbering. Use 2 to 16 words only. Return STOP if indefensible.')
TOKEN=re.compile(r"[a-zA-Z0-9]+(?:[./+-][a-zA-Z0-9]+)*")


def plan(t):
    if t not in eligible():return {}
    pairs=permutations(range(len(SPEC[t]['classes'])),2)
    rows=[dict(a=a,b=b,aim=j)for a,b in pairs for j in range(len(MOTIVE))]
    return {str(i):row for i,row in enumerate(rows)}


def jobs_path(root,step):return root/(step+'_jobs.json')
def done_path(root,step):return root/(step+'_answers.json')


def clean(raw):
    s=' '.join(raw.strip().strip('\x60"').split()).strip('. ')
    if s.lower()=='stop':return 'stop',''
    tok=TOKEN.findall(s)
    if not 2<=len(tok)<=20 or len(s)>192 or not re.search(r'[a-zA-Z]{2}',s):return 'invalid',''
    if re.search(r'^(?:no defensible|stop\b|i cannot|i can.t|here is)',s,re.I):return 'invalid',''
    return 'ok',s


def intro(t,r):
    d=catalog(calendar(t));a,b=r['a'],r['b']
    goal=SPEC[t];classes=goal['classes']
    # The archive names are prior metadata. The LLM sees no current or later values.
    return [goal['question'],f'Compare "{classes[b]}" (favored) to "{classes[a]}" (rival).',
         MOTIVE[r['aim']],str(d['about']),
         'Examples of past outcomes logged for verification: '+'; '.join(d['consequences'])+'.']


def compose(t,r,step,topic='',feedback=''):
    parts=intro(t,r)
    if step==TEXT:
        assert topic
        d=catalog(calendar(t));idx=scope(t)
        parts.extend(['Requested later fact: '+topic+'.','Searchable sources: '+'; '.join(d['descriptions'][idx])+'.',
              'Examples of fields known before the fact: '+'; '.join(d['observables'])+'.'])
    if feedback:parts.append(feedback)
    return '\n'.join([*parts,ASK if step==TOPIC else FIND])


def cfg():
    files={k:sha(file_key(v,0))for k,v in PANEL.items()}
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),layout=files,sys=digest(SYSTEM),
        topics=len(MOTIVE),model=REVISION,limit=LIMIT,temperature=0.,top_p=1.,size=RANGE,
        scripts=[sha(Path(m.__file__))for m in (value_casebooks,value_caseweather,
              value_countertopic,value_incrementask,value_singletest)])


def prepare(root,step,spec,assemble):
    f=jobs_path(root,step)
    if not f.exists():
        start=monotonic();a=assemble()
        work,_=request(a)
        size=sum(len(d)for items in a.values()for d in items.values())
        assert 0<len(work)<=size
        publish(f,dict(spec=spec,batch=a,signature=digest(a),size=size,distinct=len(work),
            longest=max(len(x[0])for x in work.values()),seconds=monotonic()-start,utc=utc()))
    v=read(f)
    assert v['spec']==spec and v['signature']==digest(v['batch'])
    return v['batch']


@lru_cache(4)
def draft(step,physical=None):
    assert step in (TOPIC,TEXT)
    first=draft(TOPIC)if step==TEXT else None
    def make():
        jobs={t:{}for t in TASKS}
        for t in TASKS:
            for i,r in plan(t).items():
                jobs[t][i]={}
                msg=''
                if first:
                    flag,msg=clean(first[t][i][FIRST])
                    if flag!='ok':continue
                jobs[t][i][FIRST]=compose(t,r,step,msg)
        return jobs
    spec=cfg()|dict(step=step,parent=sha(done_path(ROUND,TOPIC))if first else '')
    jobs=prepare(ROUND,step,spec,make)
    f=jobs_path(ROUND,step)
    print(utc(),step,read(f)['distinct'],read(f)['longest'],flush=True)
    return write(done_path(ROUND,step),f,jobs,spec,physical)


def responses():
    initial=draft(TOPIC);word=draft(TEXT)
    for t in TASKS:
        for i,r in plan(t).items():
            valid,goal=clean(initial[t][i][FIRST])
            status,query=clean(word[t][i][FIRST])if valid=='ok'else ('na','')
            yield dict(t=t,slot=int(i),arm=FIRST,**r,topic=goal,phrase=query,
                  topic_status=valid,word_status=status)


def report():
    tic=monotonic();f=ROUND/'list.json'
    spec=cfg()|dict(queries=[sha(done_path(ROUND,k))for k in (TOPIC,TEXT)])
    if not f.exists():
        entries=list(responses())
        publish(f,dict(spec=spec,items=entries,table=table(f.with_suffix('.csv'),entries),
             key=digest(entries),seconds=monotonic()-tic,utc=utc()))
    z=read(f);assert z['spec']==spec and z['key']==digest(z['items'])
    return z['items']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('job',choices=(TOPIC,TEXT,'report'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job=='report':print(utc(),Counter((r['topic_status'],r['word_status'])for r in report()))
    else:
        # Existing writer requires physical 0 on logical 2, or physical 1 on logical 3, RTX 3090 only.
        assert a.physical is not None
        draft(a.job,a.physical)
