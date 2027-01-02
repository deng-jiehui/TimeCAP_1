"""Factorial prompts: keep the earlier topic generator fixed, change what supervised the word choice.
A policy can query a published measurement or an open literal body term. No fictitious documents.
"""
from value_singlelesson import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,
    PAPER,CLOCKS,ZONE,KEEP,fields,folder,eligible,prior,combine,TRAIN,CLOSE,EARLY,ORDER,PUBLIC,SPEC,digest,
    TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,MIN,HOME,PREVIOUS,POLICIES,STANDARD,items,EXTEND,
    batches,subset_,pay,evaluate_actions,amounts,price,MAXIMUM,RIDGE,TOL,ENOUGH,accepted,
    combinations,normal,control,orientation,split_times,evidence,linked,VIEW,PLAN,
    AREA,SUMMARY,pairs,components,held)
from value_counterterms import (DESCRIPTION_,DESCRIPTION,frequency,REVISION,SYSTEM,LIMIT,write,request,words,
        BLOCK,TOKEN)
from value_countertopic import uncorrelated,N
import value_singlelesson,value_counterterms,value_countertopic,value_counterread
import csv

STOCK=AREA/'book.json'
IDEA=AREA/'wording.json'
QUERIES=AREA/'issued.json'
EFFORT='both'
HIDE='hidden_topic'
HIDDEN='hidden_writer'
COLD='both_hidden'
MIXED='false_topic'
FLIP='false_writer'
VOID='no_subject'
OLD='original'
LABEL='initial'
BARE='blank'
FREE='no_hints'
AGENDA={EFFORT:(TRUE,TRUE),HIDE:(ABSENT,TRUE),HIDDEN:(TRUE,ABSENT),COLD:(ABSENT,ABSENT),
      MIXED:(SHIFT,TRUE),FLIP:(TRUE,SHIFT),VOID:(STANDARD,TRUE),OLD:(PREVIOUS,TRUE),
      LABEL:(PLAIN,TRUE),BARE:(PLAIN,PLAIN),FREE:(TRUE,PLAIN)}
FORMAT=('For the training archive, propose one single signed search term. Write +term if a HIGH reading '
       'would favor the target over the rival, or -term if a LOW reading would support it. '
       'Select a relevant real observation, avoid coincidences and patterns unrelated to the stated goal. '
       'A useful proxy can be tested. One term only. Do not give any explanation. If there is no defensible '
       'choice, write STOP.')
SIGN=re.compile(r'([+-])\s*([a-z][a-z0-9_]*)')


@lru_cache(7)
def price_book(t):
    h=held(t);ref=read(PLAN)['meta'][t]
    g=np.asarray(ref['scores'])
    notes=list(csv.DictReader((AREA/(t+'.csv')).open()))
    entries=fields(t)[0]
    assert digest(entries)==ref['fields']and h['end'].max()<min(prior(t,TRAIN)['times'])
    data={}
    for r in notes:
        if r['unit']!='adaptive':continue
        j=int(r['slot'])
        assert r['word']==entries[j]['word']and r['service']==entries[j]['kind']
        a,b=int(r['a']),int(r['b'])
        data[a,b,j]=dict(score=float(r['scaled']),sign=int(r['polarity']),
           benefit=float(r['gain']),net=float(r['net']),n=int(r['n']),changes=float(r['better'])+float(r['worse']))
    assert len(data)==g.shape[0]*len(pairs(g.shape[-1]))
    return data,entries,g


def shortlist(t,k,a,b):
    data,v,g=price_book(t)
    positive,stable=orientation((g[:,:,b]-g[:,:,a]).T)
    rank=[int(j)for j in stable if v[j]['kind']==k]
    ordered=sorted(rank,key=lambda j:(
        -int(data[min(a,b),max(a,b),j]['n']>=ENOUGH),
        -int(data[min(a,b),max(a,b),j]['net']>=-TOL),
        -data[min(a,b),max(a,b),j]['score'],j))
    return ordered,rank,positive


@lru_cache(256)
def examples(t,k,a,b,arm):
    if arm==PLAIN:return ''
    data,v,g=price_book(t)
    orders,stable,_=shortlist(t,k,a,b)
    indices=sorted(set(orders[:N]+stable[:N]))
    names=[r['word']for r in v]
    mapped=uncorrelated(names,indices,[t,k,min(a,b),max(a,b),'shift'])if arm==SHIFT else indices
    shown=[]
    for j,u in zip(indices,mapped,strict=True):
        name=names[j]
        if arm==ABSENT:shown.append(name);continue
        item=data[min(a,b),max(a,b),u]
        sign='+' if item['sign']*(1 if a<b else -1)>0 else '-'
        x,y=g[u,:,b]-g[u,:,a]
        shown.append(f"{sign}{name} {x:+.2f} {y:+.2f} {item['benefit']:+.2f} {item['net']:+.1f} {item['n']}")
    if arm==ABSENT:return 'Past examples: '+', '.join(shown)+'.'
    return ('Older historical feedback. Each line gives a fitted sign and term, residual associations in '
           'two periods, total prediction loss saved over no search on forward dates, net decisions repaired, '
           'and trials with signal. The sign can be wrong. Positive associations mean that high readings '
           'supported the target. Look for stable, interpretable evidence. Zero means no verified improvement.\n'
           +'\n'.join(shown))


def instruction(r,feedback):
    t,k,a,b=(r[x]for x in ('t','kind','a','b'))
    goal=r['topic']
    labels=SPEC[t]['classes']
    parts=[SPEC[t]['question'],DESCRIPTION[frequency(t)],PUBLIC[k],DESCRIPTION_[k],
           f'Target "{labels[b]}" versus rival "{labels[a]}".']
    if k==PAPER:parts.append('You may propose any single English content word found in news, not just past examples.')
    else:parts.append('Permitted measurement names: '+' '.join(words(t,k)))
    parts.append(examples(t,k,a,b,feedback))
    if goal:parts.append('Selected subject: '+goal+'.')
    return '\n'.join(x for x in (*parts,FORMAT)if x)


def scenarios():
    for r in linked():
        for arm,(topic,feedback)in AGENDA.items():
            if topic==r['arm']:yield r,arm,feedback


def config():
    return dict(code=sha(Path(__file__)),parents=[sha(Path(m.__file__))for m in
        (value_singlelesson,value_counterterms,value_countertopic,value_counterread)],
        seed=SEED,seeds=list(SEEDS),source=sha(VIEW),feedback=sha(SUMMARY),examples=N,minimum=ENOUGH,
        pairs={k:list(v)for k,v in AGENDA.items()},revision=REVISION,temperature=0.,top_p=1.,
        system=digest(SYSTEM),limit=LIMIT)


@lru_cache(1)
def prepare():
    if not STOCK.exists():
        tic=monotonic()
        jobs={t:{}for t in TASKS}
        for r,arm,h in scenarios():
            box=jobs[r['t']].setdefault(str(r['slot']),{})
            assert arm not in box
            if r['status']=='ready':box[arm]=instruction(r,h)
        prompts=request(jobs)[0]
        publish(STOCK,dict(cfg=config(),jobs=jobs,digest=digest(jobs),distinct=len(prompts),
           total=sum(len(v)for m in jobs.values()for v in m.values()),longest=max(len(w[0])for w in prompts.values()),
           utc=utc(),seconds=monotonic()-tic))
    m=read(STOCK)
    assert m['cfg']==config()and m['digest']==digest(m['jobs'])
    return m['jobs']


def results(physical=None):
    return write(IDEA,STOCK,prepare(),config(),physical)


def parse(raw,k,columns):
    y=raw.strip().strip('\x60"').strip().lower().rstrip('.')
    if y=='stop':return 'declined','',0
    p=SIGN.fullmatch(y)
    if p is None:return 'format','',0
    term=p[2]
    if k==PAPER:
        if term in BLOCK or not TOKEN.fullmatch(term):return 'term','',0
    elif term not in columns:return 'field','',0
    return 'valid',term,1 if p[1]=='+'else -1


def issued():
    answers=results()
    for r,arm,h in scenarios():
        t,k,i=r['t'],r['kind'],r['slot']
        line=answers[t][str(i)].get(arm,'')
        if r['status']=='ready':status,word,sign=parse(line,k,words(t,k))
        else:
            assert not line
            status,word,sign='no_topic','',0
        yield dict(t=t,slot=i,arm=arm,feedback=h,kind=k,a=r['a'],b=r['b'],topic=r['topic'],
           source=r['service'],near=r['near'][0]if r['near']else'',raw=line,result=status,word=word,sign=sign)


@lru_cache(1)
def answers():
    cfg=config()|dict(result=sha(IDEA))
    if not QUERIES.exists():
        tic=monotonic()
        rows=list(issued())
        counts={k:dict(Counter(r['result']for r in rows if r['arm']==k))for k in AGENDA}
        assert len(set(sum(v.values())for v in counts.values()))==1
        publish(QUERIES,dict(cfg=cfg,rows=rows,table=table(QUERIES.with_suffix('.csv'),rows),
               summary=counts,checksum=digest(rows),seconds=monotonic()-tic,utc=utc()))
    m=read(QUERIES)
    assert m['cfg']==cfg and m['checksum']==digest(m['rows'])and m['table']==sha(QUERIES.with_suffix('.csv'))
    return m['rows']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('job',choices=('plan','write','seal'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job=='plan':
        prepare();r=read(STOCK)
        print(utc(),r['total'],r['distinct'],r['longest'])
    elif a.job=='write':results(a.physical)
    else:answers();print(utc(),read(QUERIES)['summary'])
