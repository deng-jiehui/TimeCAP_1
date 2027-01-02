"""Retrieve two explicitly named records, never silently promoting a reference into the actual target."""
from value_pairlessonsseq import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,write_file,eligible,
    prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,LOW,FIRST,
    SECOND,THIRD,STAGES,UNIFORM,ONLY,CONTRAST,TWO,OPTIONS,locate,partition,timeline,
    price,amounts,evaluate_actions,deliver,TOP,correct,source,registered,extra,REGISTER,BENCHMARK,CLINIC,
    MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,choose,forecast,
    ROOT,CACHE_,SEAL,PREVIOUS,MECHANISM,venues,new_prior,train,options,view,compare,producer,END,DATA,ledger,payoff,offered,infer,weights)
from value_pairlessonsseq import (WORK,INITIAL,DRAFT,TYPES,TEXT,TARGET,PEER,CLOCK,OPEN,PLANS,STYLE,SYSTEM,
    plan,PAID,HIDDEN,MOVED,parse,OUTSIDE,REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,
    vi,query,signature,storage,META,REVISION,LIMIT,clean,jobs_path,done_path,cleanid,direct,identifiers,
    index,service_info,goal,shuffle,settings,run,tag,row_title,term,headers,manifest,embed,rank,
    selected,words_for,saved,drafts)
from value_pairlessonsseq import (TOPIC,REPORT,NUM,TRAINING,FACTOR,MULTIPLIER,GUIDE,lessons,scores,
    order,numeric,moved,render,show,topics,assignments,boot)
import value_pairbrief,value_pairlessonsseq,value_duelledger,re

WRITE='dual_terms'
CLOSED=WORK/'records.json'
PILOT='draft_topic'
HEADER='numeric_words'
WRITER='numeric_topic'
RANK='numeric'
TASK=('Now inspect the proposed match. Can the returned heading actually probe the topic? '
      'Draft two record lookups to compare. Do not answer the forecast. LOCAL means the exact '
      'registered target site or instrument. REFERENCE means a comparator only, even if it has '
      'a similar name. EARLIER is a past publication, never a future observation. '
      'You may compare two references for a proxy hypothesis. Copy the role then the exact key '
      'of each record. Separate the two lookups with |. Use two distinct records. '
      'Return only the two lookups or STOP if the inventory is unfit. No explanations.')


def entries(t,k):
    field=index(t)[k]
    data=options(t,field['service'])
    return [data[j]for j in field['rows']]


def aliases(t,k):
    data=entries(t,k)
    all_=identifiers(t,data[0]['service'])
    return {i:all_[i]for i in sorted({x for a in data for x in (a['left'],a['right'])})}


def label(x):
    return x['role']+' '+x['key']+(' ('+x['name']+')'if x['name']!=x['key']else '')


def allow(t,k):
    return {frozenset((r['left'],r['right'])):r['index']for r in entries(t,k)}


def original(r):
    if r['status']==REPEAT:
        prev=next(v for v in boot()if v['task']==r['task']and v['i']==r['i'])
        assert prev['hit']==r['hit']
        return prev['text']or prev['answer']
    return r['text']or r['answer']


def prompt(r,mode):
    t=r['task'];k=r['hit'];s=index(t)[k]['service']
    group=entries(t,k)
    gains=lessons(t,s,r['a'],r['b'])
    by=defaultdict(list)
    for v in group:
        for h in ('left','right'):by[v[h]].append(v['index'])
    values={i:gains[j].mean(0)for i,j in by.items()}
    title={i:label(x)for i,x in aliases(t,k).items()}
    names=show(t,r,title,values,mode,'names')
    terms=original(r)
    body=TASK
    if s==BENCHMARK:body+=' This particular service requires the index as one record.'
    return '\n'.join([*goal(t,r),'Topic request: '+terms,'Found: '+index(t)[k]['title'],TEXT[s],
             GUIDE,'A record score averages its permitted comparisons with all alternative records.',
             *names,body])


def registry():
    out={t:{}for t in TASKS}
    items=assignments()
    for r in boot():
        t=r['task'];i=r['i']
        d=out[t][i]={}
        for k,(a,b)in FACTOR.items():
            u=items[t,i,a]
            if not u['hit']or b==NUM:continue
            d[k]=prompt(u,b)
    return out


def words(x):
    return ' '.join(re.findall('[a-z0-9]+',x.casefold()))


def resolve(q,allowed,relaxed=False):
    value=' '.join(q.strip(' .\n"\x60').split())
    role,_,name=value.partition(' ')
    target=role.upper().rstrip(':')
    supplied=target in (TARGET,PEER,CLOCK)
    if not supplied:
        if not relaxed:return 'role',None
        name=value
    if not words(name):return 'syntax',None
    ids=[]
    for j,r in allowed.items():
        keys=[r['key'],r['key']+' '+r['name']]
        if words(name)in {words(k)for k in keys}:ids.append(j)
    if len(ids)!=1:return 'unknown',None
    j=ids[0]
    if supplied and allowed[j]['role']!=target:return 'conflict',None
    return 'resolved',j


def parse_pair(raw,ids,allowed,relaxed=False):
    v=raw.strip(' ."\n\x60')
    if v.upper()=='STOP':return 'stop',-1
    if v.count('|')!=1:return 'syntax',-1
    a,b=(resolve(s,ids,relaxed)for s in v.split('|'))
    for k,j in (a,b):
        if j is None:return k,-1
    if a[1]==b[1]:return 'duplicate',-1
    pair=frozenset([a[1],b[1]])
    if pair not in allowed:return 'incomparable',-1
    return 'ok',allowed[pair]


def automatic(r):
    t=r['task'];k=r['hit'];s=index(t)[k]['service']
    g=lessons(t,s,r['a'],r['b'])
    vals={j:g[j]for j in index(t)[k]['rows']}
    ranked=order(t,r,vals,'comparison')
    return ranked[int(r['aim'])%len(ranked)]


def spec():
    return settings()|dict(owner=sha(Path(__file__)),headings=sha(REPORT),stage=WRITE,
           arms={k:list(v)for k,v in FACTOR.items()},rev=sha(Path(value_pairlessonsseq.__file__)))


def assignment(t,i,arm,choices,x):
    a,b=FACTOR[arm]
    v=choices[t,i,a];k=v['hit']
    value='';s='';role='';keys='';step='no_heading';j=alt=-1
    if k:
        s=index(t)[k]['service'];ids=aliases(t,k)
        if b==NUM:step=NUM;j=alt=automatic(v)
        else:
            value=x[t][i][arm]
            accepted=allow(t,k)
            step,j=parse_pair(value,ids,accepted)
            _,alt=parse_pair(value,ids,accepted,True)
        if j>=0:
            selected=options(t,s)[j]
            assert selected['key']==k
            pair=[ids[selected[e]]for e in ('left','right')]
            keys=' | '.join(r['key']for r in pair)
            role=' | '.join(r['role']for r in pair)
    # If a proposed day explicitly begins at cutoff, a different lead is not the same request.
    q=original(v)
    immediate=bool(re.search(r'\bnext (?:24|twenty.four) (?:hours?|hrs?)\b',q,re.I))
    return dict(t=t,i=i,a=v['a'],b=v['b'],goal=v['aim'],arm=arm,topic=a,writer=b,
          policy=v['status'],question=q,heading=k,service=s,received=value,status=step,
          index=j,relaxed=alt,instant=immediate,roles=role,names=keys)


@lru_cache(1)
def completed():
    f=CLOSED
    cfg=spec()|dict(inputs=sha(jobs_path(WORK,WRITE)),output=sha(done_path(WORK,WRITE)))
    if not f.exists():
        x=run(WRITE,spec(),registry)
        h=assignments()
        rows=[assignment(r['task'],r['i'],a,h,x)for r in boot()for a in FACTOR]
        assert all(r['index']<0 or r['index']==r['relaxed']for r in rows)
        publish(f,dict(cfg=cfg,rows=rows,signature=digest(rows),table=table(f.with_suffix('.csv'),rows),utc=utc()))
    a=read(f)
    assert a['cfg']==cfg and a['signature']==digest(a['rows'])and a['table']==sha(f.with_suffix('.csv'))
    return a['rows']


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('prepare','compute','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    v=p.parse_args()
    if v.mode=='finish':
        for arm in FACTOR:print(arm,Counter(r['status']for r in completed()if r['arm']==arm))
    else:
        if v.mode=='compute':assert v.physical in (0,1)
        run(WRITE,spec(),registry,v.physical,v.mode=='prepare')
