"""Ask for an externally verifiable risk and two distinct retrieval terms, focal and comparison."""
from value_gaugetape import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,H,MINUTE,write_file,
    SPEC,WEATHER,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,aligned,stop,
    fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare,empirical,unique_past,UNIT,K,TRAINED,MISPAIRED,AVERAGE,AXES,EPS,
    note,model,query,statements,order,combinations,permutations,pair,infer,trial_readings,evaluate_actions,ask_price,
    weights,value,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,LEVELS,FACTOR,BOTH,reserve_force,TOP,probe,seen,
    history,features,path,feed,numeric,sync,expit)
from value_casebook import CONTRACT,frequency
import value_witnessmodel,value_witnesssync,value_witnessask,value_actionloss,value_casereturn
import value_casebooks,value_casequestions,value_incrementask,value_casebook,value_countertest,value_trials
from value_gaugetape import ROOT,VAULT,MONITORS,PAIRS,marker,asset,monitor
import value_gaugetape

DRAFT=ROOT/'initial'
SENT=DRAFT/'queries.json'
ROUTES=DRAFT/'resolver.json'
TAG='matched_focal_search'
OBSERVED='requested'
BASIC='title'
PLAIN='plain'
TASK='question'
EXACT='resolved'
EVENT=('We will compare predicted rates of the SAME measurable event at two different reporting objects. '
    'What one externally verifiable event should we investigate in the reports? Write a short search topic. '
    'An occurrence, not a list, a negation, the actual benchmark outcome or a prediction. Try to be exact. '
    'Copying a recorded event description is allowed. Write 2 to 16 English words or STOP.')
FIND=('Write TWO free keyword searches for reports of this risk. The first should find a focal source linked '
    'to the target. The second should find a distinct useful comparison that shares the same broad conditions '
    'but may experience a different exposure. A common shock can make both look alike. Include an exact '
    'reporting code and descriptive keywords on EACH side. Use no claim of an actual observation. '
    'Format: focal source keywords | comparison source keywords. Use 2-12 words on each side or STOP.')


def question(t):
    return SPEC[t]['question']+' '+CONTRACT[frequency(t)]


def compose(t,r,step,topic='',feedback=''):
    z=catalog(calendar(t));a,b=r['a'],r['b'];labels=SPEC[t]['classes']
    parts=[question(t),f'Investigate "{labels[b]}" versus "{labels[a]}".',MOTIVE[r['aim']],
         'Already known: '+', '.join(fixed(t))+'.',str(z['about']),
         'Searchable proxy events: '+'; '.join(z['consequences'])+'.']
    if step==TEXT:
        assert topic
        lines=[str(z['entities'][k])+' '+v for k,v in zip(scope(t),z['descriptions'][scope(t)])]
        parts.extend(['New topic: '+topic+'.','Indexed reports: '+'; '.join(lines)+'.'])
    if feedback:parts.append(feedback)
    return '\n'.join([*parts,EVENT if step==TOPIC else FIND])


def cfg():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),template=digest(SYSTEM),setup=sha(SETUP),
         model=REVISION,vector=vi.EMB.name,limit=LIMIT,temperature=0.,top_p=1.,number=PAIRS,
         panels={c:sha(marker(c))for c in PANEL},sources=[sha(Path(m.__file__))for m in
              (value_casebook,value_casequestions,value_witnessask,value_gaugetape,value_incrementask,vi)])


@lru_cache(4)
def launch(step,physical=None):
    assert step in (TOPIC,TEXT)
    head=launch(TOPIC)if step==TEXT else None
    def make():
        jobs={t:{}for t in TASKS}
        for t in TASKS:
            for i,r in plan(t).items():
                jobs[t][i]={};x=''
                if head:
                    flag,x=clean(head[t][i][FIRST])
                    if flag!='ok':continue
                jobs[t][i][FIRST]=compose(t,r,step,x)
        return jobs
    spec=cfg()|dict(step=step,head=sha(done_path(DRAFT,TOPIC))if head else '')
    jobs=prepare(DRAFT,step,spec,make);f=jobs_path(DRAFT,step)
    print(utc(),step,read(f)['size'],read(f)['distinct'],read(f)['longest'],flush=True)
    return write(done_path(DRAFT,step),f,jobs,spec,physical)


def entries():
    proposals=launch(TOPIC);words=launch(TEXT)
    for t in TASKS:
        for i,r in plan(t).items():
            status,topic=clean(proposals[t][i][FIRST])
            flag,x,y=pair(words[t][i][FIRST])if status=='ok'else ('na','','')
            yield dict(t=t,slot=int(i),arm=FIRST,**r,topic=topic,x=x,y=y,topic_status=status,word_status=flag)


def proposals():
    tic=monotonic();spec=cfg()|dict(head=[sha(done_path(DRAFT,i))for i in (TOPIC,TEXT)])
    if not SENT.exists():
        d=list(entries())
        publish(SENT,dict(spec=spec,items=d,key=digest(d),table=table(SENT.with_suffix('.csv'),d),
                seconds=monotonic()-tic,utc=utc()))
    a=read(SENT);assert a['key']==digest(a['items'])and a['spec']==spec
    return a['items']


def queries(r):
    t=r['t'];classes=SPEC[t]['classes'];q=question(t)
    a,b=classes[r['a']],classes[r['b']]
    yield TASK,(q+' '+b,q+' '+b,q+' '+a)
    if r['topic']:
        h=r['topic']
        yield BASIC,(h,h,h)
        yield PLAIN,(h,q+' '+h,q+' '+a)
        if r['x']and r['y']:yield OBSERVED,(h,r['x'],r['y'])


def strings(rows):
    names=set()
    for r in rows:
        d=catalog(calendar(r['t']))
        for i in (0,1):names.update(statements(d,i))
        for k,(a,b,c)in queries(r):names.update([query(a,1),query(b,0),query(c,0)])
    return sorted(names)


def config(rows):return cfg()|dict(inputs=digest(rows),sent=digest(strings(rows)))


def encode(tag,rows,physical):
    assert physical in (0,1)
    # The shared loader checks RTX 3090, physical 0/1 mapped to logical 2/3, before model creation.
    with storage():vi.ingest(tag,strings(rows),physical,config(rows))


def canon(s):return re.sub(r'[^a-z0-9]+',' ',s.casefold()).strip()


def ranking(d,text,z,ix):
    keys=set(re.findall(r'[A-Za-z0-9]+',text.upper()))
    exact={k for k in ix if d['entities'][k].upper()in keys}
    return order(z,ix,exact),exact


def resolve(t,triple,vec):
    topic,x,y=triple;z=catalog(calendar(t));ix=scope(t)
    def scores(s,i):
        v=vec[signature(query(s,i))].astype(float)
        a=np.stack([vec[signature(k)]for k in statements(z,i)])@v
        assert np.isfinite(a).all()
        return a
    a,b,c=scores(topic,1),scores(x,0),scores(y,0)
    exact=[j for j,v in enumerate(z['consequences'])if canon(v)==canon(topic)]
    j=int(exact[0])if exact else int(a.argmax())
    p,h=ranking(z,x,b,ix);q,g=ranking(z,y,c,ix)
    collision=p[0]==q[0]
    blocked=bool(collision and h and g and h==g)
    return dict(event=j,meaning=z['consequences'][j],literal=bool(exact),score=float(a[j]),
           focus=p.tolist(),reference=q.tolist(),primary=z['entities'][p[0]],second=z['entities'][q[0]],
           exact=[len(h),len(g)],collision=bool(collision),blocked=blocked)


def index(tag,rows,file):
    tic=monotonic();src=META/(tag+'.json')
    spec=config(rows)|dict(vectors=sha(src))
    if not file.exists():
        assert read(src)['spec']['training']==config(rows)
        with storage():vec=vi.check_vectors(strings(rows),src)
        items=[];cache={}
        for r in rows:
            found={}
            for k,abc in queries(r):
                key=(r['t'],abc)
                if key not in cache:cache[key]=resolve(*key,vec)
                found[k]=cache[key]
            items.append(r|dict(found=found))
        publish(file,dict(spec=spec,items=items,digest=digest(items),table=table(file.with_suffix('.csv'),items),
              count=len(cache),seconds=monotonic()-tic,utc=utc()))
    a=read(file);assert a['spec']==spec and a['digest']==digest(a['items'])
    return a['items']


@lru_cache(1)
def initial():return index(TAG,proposals(),ROUTES)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('job',choices=(TOPIC,TEXT,'list','encode','route'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job in (TOPIC,TEXT):
        assert a.physical in (0,1)
        launch(a.job,a.physical)
    if a.job=='list':print(utc(),Counter((r['topic_status'],r['word_status'])for r in proposals()))
    if a.job=='encode':encode(TAG,proposals(),a.physical)
    if a.job=='route':print(utc(),Counter((v['literal'],v['blocked'])for r in initial()
                                          for k,v in r['found'].items()if k==OBSERVED))
