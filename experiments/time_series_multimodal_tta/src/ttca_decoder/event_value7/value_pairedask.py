"""One free retrieval topic to choose a source document. One free cue to locate evidence inside it."""
from value_casequestions import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,SPEC,write_file,
    combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,possible,pay,amounts,price,accepted,MAXIMUM,
    RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,freeze,metadata,
    review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,storage,vi,META,
    signature,permutations,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,prepare)
from value_data import fixed
from value_meaningbank import (normalize,query,labels,load,calendar,state,MAX_AGE,DIM)
from value_asksets import DESCRIPTION,frequency
import value_casequestions,value_meaningbank,value_countertopic,value_incrementask,value_singletest

STORE=OUT/'passage_control'
FIRST_DIR=STORE/'first'
STORE_PAIRS=CACHE/'passage_control'
SEARCH='passage_control_first'
TOPICS=FIRST_DIR/'proposals.json'
FIND_TOPIC=('Choose a specific issue to research in dated public reports. Write an English search topic '
      'that can select useful articles or bulletins. Focus on a signal that could be missing from the '
      'known information. Do not announce an event as observed. Use 2 to 16 words or STOP.')
FIND_SPAN=('What wording in one part of an article would be useful even if the rest merely discusses '
      'this issue? Write a search string likely to find a specific relevant statement in the body. '
      'Use 2 to 16 English words. Do not describe the search or answer the forecast. You may say STOP.')
AUTO='question'
CLASS='class'
TASK='task'
BASIC='direct'
HELP='issue'
DEFAULTS=(AUTO,CLASS,TASK)


def prompt(t,r,step,issue='',feedback=''):
    spec=SPEC[t];names=spec['classes']
    parts=[spec['question'],DESCRIPTION[frequency(t)],'Already known: '+', '.join(fixed(t))+'.',
         f'Distinguish "{names[r["b"]]}" (favored) from "{names[r["a"]]}" (rival).',MOTIVE[r['aim']]]
    if step==TEXT:
        assert issue
        parts.extend(['The article topic is: '+issue+'.',
            'Look for evidence beyond a typical passage in this very same document.'])
    if feedback:parts.append(feedback)
    parts.append(FIND_TOPIC if step==TOPIC else FIND_SPAN)
    return '\n'.join(parts)


def settings():
    return dict(script=sha(Path(__file__)),system=digest(SYSTEM),setup=sha(SETUP),model=REVISION,
       seed=SEED,seeds=list(SEEDS),temperature=0.,top_p=1.,limit=LIMIT,
       sources=[sha(Path(m.__file__))for m in
           (value_casequestions,value_countertopic,value_meaningbank,value_incrementask,value_singletest)])


def draft(step,physical=None):
    assert step in (TOPIC,TEXT)
    previous=draft(TOPIC)if step==TEXT else None
    def build():
        jobs={t:{}for t in TASKS}
        for t in TASKS:
            for i,r in plan(t).items():
                jobs[t][i]={};issue=''
                if previous:
                    flag,issue=clean(previous[t][i][FIRST])
                    if flag!='ok':continue
                jobs[t][i][FIRST]=prompt(t,r,step,issue)
        return jobs
    spec=settings()|dict(step=step,parent=sha(done_path(FIRST_DIR,TOPIC))if previous else '')
    jobs=prepare(FIRST_DIR,step,spec,build);f=jobs_path(FIRST_DIR,step)
    print(utc(),step,read(f)['distinct'],read(f)['longest'],flush=True)
    return write(done_path(FIRST_DIR,step),f,jobs,spec,physical)


def entries():
    topic=draft(TOPIC);terms=draft(TEXT)
    for t in TASKS:
        for i,r in plan(t).items():
            flag,subject=clean(topic[t][i][FIRST])
            status,phrase=clean(terms[t][i][FIRST])if flag=='ok'else ('na','')
            yield dict(t=t,slot=int(i),arm=FIRST,**r,topic=subject,phrase=phrase,
                       topic_status=flag,word_status=status)


def saved():
    tic=monotonic()
    spec=settings()|dict(files=[sha(done_path(FIRST_DIR,k))for k in (TOPIC,TEXT)])
    if not TOPICS.exists():
        items=list(entries())
        publish(TOPICS,dict(spec=spec,items=items,key=digest(items),seconds=monotonic()-tic,
                table=table(TOPICS.with_suffix('.csv'),items),utc=utc()))
    m=read(TOPICS);assert m['spec']==spec and m['key']==digest(m['items'])
    return m['items']


def automatic(t):
    d=SPEC[t];s=d['question']
    yield AUTO,s,s
    for label in d['classes']:
        direct=s+' '+label
        yield CLASS,direct,direct
        yield TASK,s,direct


def strings(items):
    keys=set()
    for t in TASKS:
        if t in eligible():
            for _,x,y in automatic(t):keys.update([query(x),query(y)])
    for r in items:
        if r['topic']:keys.add(query(r['topic']))
        if r['phrase']:keys.add(query(r['phrase']))
    return sorted(keys)


def params(items):
    return dict(owner=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),model=vi.EMB.name,
          questions=digest(items),size=len(strings(items)),source=sha(Path(vi.__file__)))


def embed(name,items,physical):
    assert physical in (0,1)
    # The inherited loader validates the 3090 UUID and logical 2 or 3 for physical 0 or 1.
    with storage():vi.ingest(name,strings(items),physical,params(items))


def probes(name,items):
    f=META/(name+'.json');assert read(f)['spec']['training']==params(items)
    with storage():v=vi.check_vectors(strings(items),f)
    def get(text):return v[signature(query(text))]
    return get


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=(TOPIC,TEXT,'embed','list'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.step=='list':
        print(Counter((r['topic_status'],r['word_status'])for r in saved()))
    else:
        assert a.physical is not None
        if a.step=='embed':embed(SEARCH,saved(),a.physical)
        else:draft(a.step,a.physical)
