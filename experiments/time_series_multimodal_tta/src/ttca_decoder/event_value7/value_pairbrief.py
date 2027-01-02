"""Cold start for competing questions. A reference name is a public record address, not a model action."""
from value_duelledger import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,write_file,eligible,
    prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,LOW,FIRST,
    SECOND,THIRD,STAGES,UNIFORM,ONLY,CONTRAST,TWO,OPTIONS,locate,partition,timeline,
    price,amounts,evaluate_actions,deliver,TOP,correct,source,registered,extra,REGISTER,BENCHMARK,CLINIC,
    MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,choose,forecast,
    ROOT,CACHE_,SEAL,PREVIOUS,MECHANISM,venues,new_prior,train,options,view,compare,producer,END,DATA,ledger,payoff,offered,infer,weights)
import value_contrastbase
from value_inquiry import (prepare,write,jobs_path,done_path,vi,query,signature,storage,META,
     REVISION,LIMIT,clean,base,fetch)
from value_casequestions import plan,PAID,HIDDEN,MOVED,SYSTEM
from value_feedbackplan import parse,OUTSIDE,PREVIOUS as REPEAT
from value_localmenu import BOTH,NO_TOPIC,NO_WORD,NEITHER
import value_duelledger,value_casequestions,value_inquiry,value_incrementask
import re

WORK=ROOT/'competing_verified'
INITIAL='seed_question'
DRAFT=WORK/'drafts.json'
TYPES={POINT:'station forecasts',AREA:'district forecasts',SECTORS:'US industry funds',
   BENCHMARK:'S&P 500 cash index vs one US industry fund',REPORTS:'prior surveillance publications',
   CLINIC:'US clinical laboratory publications'}
TEXT={POINT:'Only the forecast valid for the target day, which can start at cutoff or a day later.',
      AREA:'Only the forecast valid for the target day, which can start at cutoff or a day later.',
      SECTORS:'Only synchronized trades over the hour ending 20 min before cutoff. No fund flows.',
      BENCHMARK:'Synchronized hour ending 20 min before cutoff. This is a US index, never the Japanese index.',
      REPORTS:'Pneumonia and influenza death registration. Not a virus test.',
      CLINIC:'Laboratory influenza tests. Not death registration.'}
TARGET='LOCAL'
PEER='REFERENCE'
CLOCK='EARLIER'
OPEN='NEW'
PLANS=('Find a focused warning the broad average may have missed.',
       'What difference would distinguish an isolated move from a widespread one?',
       'Which contrast could reveal a change masked by the overall trend?')
STYLE=('Choose ONE reported quantity to compare in two separate search results. The search terms for '
       'the two records will be written later. No current values are visible. Write a free English '
       'query of 2 to 18 words including the archive and the exact measurement and period you want. '
       'You can focus on something else by writing NEW then your free search for an outside event '
       'or record. Reply only with the query or STOP to keep the forecast. No calculations, symbols '
       'for arithmetic, invented events or explanations.')


def cleanid(name):return ''.join(re.findall('[a-z0-9]+',name.casefold()))


def direct(query,title,marker):
    # Direct site assignments are the same ones verified before any forecast outcomes.
    # Exact full instrument names may also occur in the task question. No partial name match.
    label='S&P 500 US stock index' if title=='S&P 500 US cash stock index' else title
    needle=' '.join(re.findall('[a-z0-9]+',label.lower()))
    sentence=' '.join(re.findall('[a-z0-9]+',query.lower()))
    return bool(marker)or (len(needle)>=8 and ' '+needle+' ' in ' '+sentence+' ')


@lru_cache(25)
def identifiers(t,s):
    z=source(t,s)
    a=SPEC[t]['question']
    out={}
    for i,n in enumerate(z['keys']):
        target=direct(a,z['names'][i],z['central'][i])
        label=str(n);text=str(z['names'][i])
        out[i]=dict(role=TARGET if target else PEER,key=label,name=text)
    return out|{-1:dict(role=CLOCK,key=PREVIOUS,name='previous distinct available edition of this series')}


@lru_cache(7)
def index(t):
    out={}
    for s in venues(t):
        for r in options(t,s):
            g=out.setdefault(r['key'],dict(service=s,key=r['key'],metric=int(r['metric']),
                    title=TYPES[s]+' '+r['quantity'],rows=[]))
            g['rows'].append(r['index'])
    return out


def service_info(t):
    parts=[]
    for s in dict.fromkeys(x['service']for x in index(t).values()):
        permitted={i for r in options(t,s)for i in (r['left'],r['right'])}
        local=[r['key']for j,r in identifiers(t,s).items()if r['role']==TARGET and j in permitted]
        names=', '.join(local)or 'none, reference only'
        parts.append(TYPES[s]+' ('+TEXT[s]+' Direct reference: '+names+').')
    return parts


def goal(t,r):
    labels=SPEC[t]['classes']
    return [SPEC[t]['question'],'Forecast after any automatic report: '+labels[r['b']]+'.',
            'Investigate what could instead support '+labels[r['a']]+'.',PLANS[r['aim']]]


def shuffle(t,r,fields,why):
    return sorted(fields,key=lambda k:digest([SEED,t,int(r['a']),int(r['b']),int(r['aim']),why,str(k)]))


def requests():
    results={t:{}for t in TASKS}
    for t in TASKS:
        x=index(t)
        if not x:continue
        for i,r in plan(t).items():
            fields='\n'.join(x[k]['title']for k in shuffle(t,r,x,'fields'))
            parts=[*goal(t,r),*service_info(t),'Searchable report headings:',fields,STYLE]
            results[t][i]={INITIAL:'\n'.join(parts)}
    return results


def settings():
    return dict(protocol=sha(Path(__file__)),training=sha(END),seed=SEED,seeds=list(SEEDS),start=sha(SEAL),
        revision=REVISION,temperature=0.,top_p=1.,limit=LIMIT,system=digest(SYSTEM),
        sources=[sha(Path(m.__file__))for m in (value_casequestions,value_contrastbase,value_duelledger,
           value_inquiry,value_incrementask)])


def run(step,cfg,fn,physical=None,only=False):
    batch=prepare(WORK,step,cfg,fn);f=jobs_path(WORK,step)
    a=read(f)
    print(utc(),step,a['size'],a['distinct'],a['longest'],flush=True)
    if not only:return write(done_path(WORK,step),f,batch,cfg,physical)


def tag(step):return 'competing_archive_'+step


def row_title(v):return 'Report on '+v


def term(x):return query(x,2)


def headers():
    return sorted({row_title(r['title'])for t in TASKS for r in index(t).values()})


def manifest(step,words,cfg):
    return dict(settings=cfg,encoder=vi.EMB.name,request=sha(jobs_path(WORK,step)),answers=sha(done_path(WORK,step)),
                vocabulary=digest(words))


def embed(step,words,cfg,physical):
    # Verify the remapped physical RTX 3090 again before the shared encoder is loaded.
    assert physical in (0,1)
    with storage():vi.ingest(tag(step),words,physical,manifest(step,words,cfg))


def rank(t,q,vec):
    known=index(t)
    y=vec[signature(term(q))].astype(float)
    return sorted(known,key=lambda k:(-int(cleanid(q)==cleanid(known[k]['title'])),
       -float(y@vec[signature(row_title(known[k]['title']))].astype(float)),k))


def selected(t,question,vec,prev=''):
    status,text=parse(question)
    if status==REPEAT and not prev:status='invalid'
    hit=rank(t,text,vec)[0]if status=='ok'else prev if status==REPEAT else ''
    return dict(status=status,text=text,hit=hit)


def words_for(rows):
    vocab=set(headers())
    for row in rows:
        k,x=parse(row['answer'])
        if k=='ok':vocab.add(term(x))
    return sorted(vocab)


def saved(step,rows,words,cfg,f):
    token=tag(step);meta=manifest(step,words,cfg)
    source_=meta|dict(vectors=sha(META/(token+'.json')))
    if not f.exists():
        vec=fetch(token,words,meta)
        out=[r|selected(r['task'],r['answer'],vec,r.get('old',''))for r in rows]
        publish(f,dict(config=source_,rows=out,signature=digest(out),utc=utc(),table=table(f.with_suffix('.csv'),out)))
    v=read(f)
    assert v['config']==source_ and v['signature']==digest(v['rows'])and v['table']==sha(f.with_suffix('.csv'))
    return v['rows']


@lru_cache(1)
def first():
    a=run(INITIAL,settings(),requests)
    return [dict(task=t,i=i,**plan(t)[i],answer=x[INITIAL])for t in TASKS for i,x in a[t].items()]


def drafts():
    d=first()
    return saved(INITIAL,d,words_for(d),settings(),DRAFT)


def go(mode,physical=None):
    if mode in ('compute','embed'):assert physical in (0,1)
    if mode=='prepare':run(INITIAL,settings(),requests,only=True)
    elif mode=='compute':run(INITIAL,settings(),requests,physical)
    elif mode=='embed':embed(INITIAL,words_for(first()),settings(),physical)
    else:print(Counter(x['status']for x in drafts()))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('prepare','compute','embed','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    v=p.parse_args();go(v.mode,v.physical)
