"""Free contrastive event questions. The second action searches for a group of reporting sources."""
from value_witnessmodel import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,address,
    fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,price,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare,empirical,unique_past,UNIT,K,
    ROOT,VAULT,BEFORE,TRAINED,MISPAIRED,AVERAGE,AXES,EPS,EVENT_MIN,CLOSE_BY,DECLARED,aligned,note,model)
import value_witnessmodel,value_casebooks,value_casehistory,value_pairedask
from value_caseindex import query,statements,order
from value_casequestions import TOKEN
from itertools import combinations,permutations
import value_caseindex,value_casequestions,value_countertopic,value_incrementask

DRAFT=ROOT/'proposals'
IDEAS=DRAFT/'requests.json'
WORDS='witness_queries'
FIRST_MAP=DRAFT/'search.json'
MAX_SOURCES=3
SUBJECT=('Write two DIFFERENT event phrases as a search topic. The first would favor the preferred outcome. '
   'The second is a specific alternative that could look similar or support the rival. Both must be '
   'observable later at the same source. Use natural English and distinguish their direction precisely. '
   'Do not forecast the target. Format exactly: short event phrase | alternative event phrase. '
   'Use 2-12 words on each side, or return STOP only if a comparison is indefensible.')
SOURCE=('Write one English keyword string to search for the most informative sources for this contrast, '
   'including up to three relevant instrument or location names and the kind of evidence needed. '
   'One search can retrieve three source reports. Use 2-16 words. Do not state a forecast, claim a finding '
   'or specify a rule. You can write STOP if unsupported.')
MATCH='direct'
TASK='class'
SEARCH='prompt'
ACTUAL='written'


def pair(raw):
    if raw.strip().strip('.').lower()=='stop':return 'stop','',''
    terms=raw.strip().strip('|').split('|')
    if len(terms)!=2:return 'invalid','',''
    a,b=map(clean,terms)
    if a[0]!=b[0] or a[0]!='ok' or a[1].casefold()==b[1].casefold():return 'invalid','',''
    return 'ok',a[1],b[1]


def context(t,r,step,x='',y='',feedback=''):
    z=catalog(calendar(t))
    a,b=r['a'],r['b'];keys=SPEC[t]['classes']
    lines=[SPEC[t]['question'],'Already known: '+', '.join(fixed(t))+'.',
           f'Preferred class: "{keys[b]}". Rival class: "{keys[a]}".',
           MOTIVE[r['aim']],str(z['about']),
           'The monitor estimates the probability of each of these events: '+'; '.join(z['consequences'])+'.',
           'A free search phrase maps to the closest recorded proxy. Past observations are used to '
           'train the monitor. Only reports already issued by decision time are available.']
    if step==TEXT:
        assert x and y
        lines.extend(['Topic: '+x+' | '+y,
                 'Directory: '+'; '.join(z['descriptions'][scope(t)])+'.',
                 'Search for reports, not advice. Examples of visible readings: '+'; '.join(z['observables'])+'.'])
    if feedback:lines.append(feedback)
    lines.append(SUBJECT if step==TOPIC else SOURCE)
    return '\n'.join(lines)


def config():
    return dict(program=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),setup=sha(SETUP),
        parents=[sha(Path(m.__file__))for m in (value_casebooks,value_caseindex,value_casequestions,
              value_witnessmodel,value_countertopic,value_incrementask,vi)],
        directory={c:sha(note(c,0))for c in PANEL},max_sources=MAX_SOURCES,vector=vi.EMB.name,
        model=REVISION,limit=LIMIT,system=digest(SYSTEM),temperature=0.,top_p=1.)


@lru_cache(4)
def launch(step,physical=None):
    assert step in (TOPIC,TEXT)
    head=launch(TOPIC)if step==TEXT else None
    def make():
        jobs={t:{}for t in TASKS}
        for t in TASKS:
            for i,r in plan(t).items():
                jobs[t][i]={};x=y=''
                if head:
                    flag,x,y=pair(head[t][i][FIRST])
                    if flag!='ok':continue
                jobs[t][i][FIRST]=context(t,r,step,x,y)
        return jobs
    cfg=config()|dict(step=step,head=sha(done_path(DRAFT,TOPIC))if head else '')
    jobs=prepare(DRAFT,step,cfg,make);f=jobs_path(DRAFT,step)
    print(utc(),step,read(f)['size'],read(f)['distinct'],read(f)['longest'],flush=True)
    return write(done_path(DRAFT,step),f,jobs,cfg,physical)


def entries():
    topics=launch(TOPIC);words=launch(TEXT)
    for t in TASKS:
        for i,r in plan(t).items():
            flag,x,y=pair(topics[t][i][FIRST])
            ok,w=clean(words[t][i][FIRST])if flag=='ok'else ('na','')
            yield dict(t=t,slot=int(i),**r,arm=FIRST,x=x,y=y,w=w,topic_status=flag,word_status=ok)


@lru_cache(1)
def proposals():
    tic=monotonic()
    cfg=config()|dict(inputs=[sha(done_path(DRAFT,i))for i in (TOPIC,TEXT)])
    if not IDEAS.exists():
        data_=list(entries())
        publish(IDEAS,dict(config=cfg,items=data_,key=digest(data_),table=table(IDEAS.with_suffix('.csv'),data_),
                    seconds=monotonic()-tic,utc=utc()))
    a=read(IDEAS)
    assert a['config']==cfg and a['key']==digest(a['items'])
    return a['items']


def terms(r):
    t=r['t'];s=SPEC[t];n=s['classes'];q=s['question']
    x,y,w=r['x'],r['y'],r['w']
    a,b=n[r['a']],n[r['b']]
    # A transparent, label-text comparator and a second semantic search comparator.
    yield TASK,(q+' '+b,q+' '+a,q)
    yield SEARCH,(b,a,q+' '+b)
    if x and y:
        yield MATCH,(x,y,x+' vs '+y)
        if w:yield ACTUAL,(x,y,w)


def corpus(items):
    words=set()
    for r in items:
        d=catalog(calendar(r['t']))
        for i in (0,1):words.update(statements(d,i))
        for k,(x,y,w)in terms(r):words.update((query(x,1),query(y,1),query(w,0)))
    return sorted(words)


def vector_spec(items):return config()|dict(items=digest(items),strings=digest(corpus(items)))


def encode(tag,items,physical):
    # The shared embedding loader checks 3090 identity, physical 0/1 mapped to visible logical 2/3.
    assert physical in (0,1)
    with storage():vi.ingest(tag,corpus(items),physical,vector_spec(items))


def match(t,abc,vec):
    d=catalog(calendar(t));x,y,w=abc
    def sim(q,i):
        a=vec[signature(query(q,i))].astype(float)
        v=np.stack([vec[signature(k)]for k in statements(d,i)])@a
        assert np.isfinite(v).all()
        return v
    # Identical matches are not forcibly mapped to a different event. Log as a collapsed contrast.
    a,b,p=sim(x,1),sim(y,1),sim(w,0)
    j=int(np.argmax(a));k=int(np.argmax(b))
    ix=scope(t);codes=set(re.findall(r'\b[A-Z0-9]{2,}\b',w))
    exact={h for h in ix if d['entities'][h]in codes}
    who=order(p,ix,exact)[:MAX_SOURCES]
    return dict(i=j,j=k,collapsed=j==k,which=who.tolist(),issuers=d['entities'][who].tolist(),
             one=d['consequences'][j],other=d['consequences'][k],
             cosine=[float(a[j]),float(b[k])]+p[who].tolist(),exact=len(exact))


def index(tag,rows,path):
    tic=monotonic();meta=META/(tag+'.json')
    cfg=vector_spec(rows)|dict(manifest=sha(meta))
    if not path.exists():
        assert read(meta)['spec']['training']==vector_spec(rows)
        with storage():vec=vi.check_vectors(corpus(rows),meta)
        data_=[];cache={}
        for r in rows:
            found={}
            for k,abc in terms(r):
                key=(r['t'],abc)
                if key not in cache:cache[key]=match(*key,vec)
                found[k]=cache[key]
            data_.append(r|dict(found=found))
        publish(path,dict(config=cfg,items=data_,key=digest(data_),table=table(path.with_suffix('.csv'),data_),
           unique=len(cache),seconds=monotonic()-tic,utc=utc()))
    a=read(path);assert a['config']==cfg and a['key']==digest(a['items'])
    return a['items']


@lru_cache(1)
def first():return index(WORDS,proposals(),FIRST_MAP)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('job',choices=(TOPIC,TEXT,'list','encode','lookup'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job in (TOPIC,TEXT):
        assert a.physical in (0,1)
        launch(a.job,a.physical)
    if a.job=='list':print(utc(),Counter((r['topic_status'],r['word_status'])for r in proposals()))
    if a.job=='encode':encode(WORDS,proposals(),a.physical)
    if a.job=='lookup':print(utc(),Counter((k,u['collapsed'])for r in first()for k,u in r['found'].items()))
