"""Turn arbitrary topic text into the most specific exact recurring title match on older dates."""
from value_issueread import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,SETUP,
    ArgumentParser,digest,lru_cache,Counter,defaultdict,ROOT,BANK,TRACES,EARLY,TRAIN,CLOSE,MODES,FRESH,
    tag,inbox,match,title,spans,ref,FIRST_ID,eligible,combine,prior,
    batches,subset_,possible,pay,amounts,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,
    REDACT,ALWAYS,starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,
    BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,FAKE_WORD,FACTOR,LEVELS,TOP,PREMIUM,probe,seen,
    AUTO,QUERY,TARGET,FULL,WILD,DIRECTION,LEARNED,TYPES,menus,training_data,ledger,estimate,
    all_receipts,read_all,PREPARED,MENU,value,weights,bids,reserve_force,unique_int)
import value_issueread,value_issuemenu,value_issuenext,value_issuelexicon,value_topicprobe,value_assimilate
from value_issuemissing import (REPORT,measurement,replay,qualify,updated)
from value_issueground import (QUESTIONS as EARLIER,ANSWERS as PREVIOUS,questions as earlier,answers as before,
    brief,STAR,rank,STAT,EXTRA,SCHEME,parents,TOPIC,TEXT,PAID,HIDDEN,MOVED,MOTIVE,SPEC,fixed,plan,jobs_path,
    done_path,prepare,write,REVISION,SYSTEM,LIMIT,HEADS,CUES,MIN,parse,inspect,positions,headlines,retrieve,
    corpus,periods,stable,grade,detail,learn,display,ratings,words,re)
from value_issuemenu import (WILD_NONE,index_,optimize,cue,SPANS,EVERY,EVERYTHING,PLAIN,FIXED,SAME_CUE,
    POSITIVE,WRONG,FIRST,LEVEL_A,CONTROL,ADAPTED,orientation)
import value_issueground,value_issuemissing,value_issueask

ROOM=ROOT/'rewrite'
DIR=BANK/'rewrite'
LESSONS=ROOM/'headings.json'
AUTHORED=ROOM/'phrases.json'
REVISED=ROOM/'ready.json'
RESERVE=ROOM/'evolution'
BASE='base'
BRIEF=('Write a short keyword search for new article TITLES. The training search engine retains the '
 'most specific recurring combination of your words. Missing issues cannot be replaced with unrelated '
 'news. Choose words from any topic. A recurring publication may be more useful than a one-time '
 'headline. The body will be searched by a separate tool. Output only your search, no instructions '
 'or explanation. STOP if no publication could plausibly help.')
PROMPT=('Write one short English search (prefer 1 to 5 literal keywords) for statements inside this '
 'kind of publication that might favor the indicated outcome over the other outcome. The search engine '
 'measures how often each distinct word occurs in a passage. You can use new words or copy promising '
 'ones. No numbers, punctuation, opposing group, instructions or explanation. STOP if indefensible.')
BAD=re.compile(r'^(?:stop\b|i cannot|i can.t|no (?:suitable|defensible|useful|relevant|appropriate)|'
               r'there is no|as an ai|sorry|here are|here is)',re.I)


def terms(raw):
    u=' '.join(raw.strip(' .\t\n\x60"').split())
    if not u or BAD.search(u):return ()
    return match(u)


def resolve(raw,topics,days,minimum):
    # Intersect on individual titles before counting distinct dates. Two articles received
    # together can never supply different parts of a single exact title query.
    tokens=set(terms(raw))
    if not tokens:return '',0,0
    assert len(topics)==len(days)
    rows=defaultdict(set)
    for label,d in zip(topics,days):
        w=frozenset(tokens&label)
        if w:rows[w].add(int(d))
    if not rows:return '',0,0
    # Generate exact frequent subsets level by level. No query may gain a new token here.
    support={x:set()for x in tokens}
    for group in rows:
        for x in group:support[x].add(group)
    def count(groups):
        return len({d for group in groups for d in rows[group]})
    best=(0,0,())
    def visit(group,candidates):
        nonlocal best
        if len(group)+len(candidates)<best[0]:return
        for j,(w,ds)in enumerate(candidates):
            q=group+(w,)
            item=(len(q),count(ds),q)
            if item[:2]>best[:2]or(item[:2]==best[:2]and q<best[2]):best=item
            shared=[]
            for u,v in candidates[j+1:]:
                seen=ds&v
                if count(seen)>=minimum:shared.append((u,seen))
            visit(q,shared)
    visit((),[(w,v)for w,v in sorted(support.items())if count(v)>=minimum])
    return ' '.join(best[2]),best[1],len(rows.get(frozenset(tokens),()))


@lru_cache(1200)
def contract(t,raw):
    u,ptr,halves=periods(t)
    words_=headlines(t,EARLY)
    d=inbox(t,EARLY);idx=np.flatnonzero(np.isin(d['date'],ptr))
    q,n,exact=resolve(raw,[words_[i]for i in idx],d['date'][idx],MIN)
    if q:
        assert len(q.split())<=len(terms(raw))and set(q.split())<=set(terms(raw))
        assert inspect(t,q)['days']==n
    return q,n,exact


def config(step):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),initial=sha(EARLIER),first=sha(PREVIOUS),
      previously=sha(TRACES),minimum=MIN,step=step,system=digest(SYSTEM),model=REVISION,temperature=0.,
      top_p=1.,limit=LIMIT,inputs=sha(LESSONS)if step==TEXT else '',
      parents=[sha(Path(m.__file__))for m in (value_issueground,value_issuelexicon,value_issuenext,value_issueask)])


@lru_cache(1)
def previous():
    return {(r['t'],r['slot'],r['arm']):r for r in earlier()}


def front(t,r,i,k):
    past=previous()[t,i,k]
    q,n,exact=contract(t,past['raw'])
    vals=ratings(t,r)
    v=display(vals,np.ones_like(vals,bool),k)
    lines=brief(t,r)+['Your original goal: '+(parents()[t,i]['topic']or 'undefined')+'.',
        'Last attempted search: '+(past['raw']or 'none')+'. Earlier days matching every indexed word: '+str(exact)+'.',
        'Recurring words that could be retained: '+(q or 'none')+'. Days with this result: '+str(n)+'.',
        'Below are common words in past titles, days with a result, and strength of association of their '
        'body words with forecast errors sustained in two earlier periods. Larger is more useful. '
        'A question mark means hidden. Zero can also mean not enough cases.',
        'Keyword / days / strength']
    for (w,a),value_ in zip(learn()[t]['groups'].items(),v):
        if w!=STAR:lines.append(f"{w} / {a['days']} / {value_}")
    return '\n'.join([*lines,BRIEF])


def trail(t,r,i,m,k,side):
    # Keep competitors in separate calls. Never infer a second answer from an invalid separator.
    spec=SPEC[t];a,b=r['a'],r['b']
    if side=='against':a,b=b,a
    data_=m['content']
    lines=[spec['question'],'Information already used: '+', '.join(fixed(t))+'.',
        'Find evidence for '+spec['classes'][b]+' instead of '+spec['classes'][a]+'.',MOTIVE[r['aim']],
        'Type of publication identified by these title terms: '+m['topic']+'.',
        'Earlier search objective: '+(parents()[t,i]['topic']or 'unspecified')+'.',
        'Days with matching issues: '+str(data_['days'])+'.',
        'For terms observed in past bodies: occurrences in issues, followed by incremental association '
        'with your preferred outcome in two past periods. Positive favors the requested side. '
        'Negative favors the other side, zero can mean not enough data. A question mark means hidden.']
    x=detail(data_,a,b)
    by=[display(v,np.ones(v.shape,bool),k)for v in x]
    for name,n,y,z in zip(data_['words'],data_['observations'],*by):
        lines.append(f'{name} / {n} / {y} / {z}')
    return '\n'.join([*lines,PROMPT])


def jobs(step):
    if step==TEXT:d={(v['t'],v['slot'],v['arm']):v for v in headings()}
    batch={t:{}for t in TASKS}
    for t in TASKS:
        for j,r in plan(t).items():
            i=int(j);entry=batch[t][j]={}
            if step==TOPIC:
                for k in LEVELS:entry[k]=front(t,r,i,k)
            else:
                for k,(goal,how)in SCHEME.items():
                    m=d[t,i,goal]
                    if not m['topic']:continue
                    for side in ('for','against'):entry[k+'_'+side]=trail(t,r,i,m,how,side)
    return batch


@lru_cache(6)
def launch(step,physical=None,only=False):
    if step==TEXT:headings()
    cfg=config(step);f=jobs_path(RESERVE,step)
    batch=prepare(RESERVE,step,cfg,lambda:jobs(step))
    v=read(f);print(utc(),step,v['size'],v['distinct'],v['longest'],flush=True)
    if not only:return write(done_path(RESERVE,step),f,batch,cfg,physical)


def topics():
    raw=launch(TOPIC)
    for t in TASKS:
        for j,r in plan(t).items():
            for k in (*LEVELS,STAT):
                if k==STAT:
                    text=heading=rank(t,r)
                    full=count=learn()[t]['groups'][heading]['days']
                else:
                    text=raw[t][j][k]
                    heading,count,full=contract(t,text)
                m=inspect(t,heading)if heading else {}
                yield dict(t=t,slot=int(j),arm=k,**r,raw=text,topic=heading,days=count,literal=full,content=m)


def wording(a,b):
    pos=set(terms(a));neg=set(terms(b));same=pos&neg
    both=sorted(pos-same)+sorted(neg-same)
    weights=[1]*len(pos-same)+[-1]*len(neg-same)
    return both,weights,sorted(same)


def formulas():
    raw=launch(TEXT)
    rows={(v['t'],v['slot'],v['arm']):v for v in headings()}
    for t in TASKS:
        for j,r in plan(t).items():
            for k,(goal,how)in SCHEME.items():
                z=rows[t,int(j),goal];a,b=(raw[t][j].get(k+'_'+x,'')for x in ('for','against'))
                labels,sign,same=wording(a,b)
                yield dict(t=t,slot=int(j),arm=k,**r,topic=z['topic'],days=z['days'],mode=goal,
                   for_=a,against=b,terms=labels,sign=sign,common=same)


@lru_cache(2)
def saved(step):
    f=LESSONS if step==TOPIC else AUTHORED
    cfg=config(step)|dict(generated=sha(done_path(RESERVE,step)))
    if not f.exists():
        tic=monotonic();rows=list(topics()if step==TOPIC else formulas())
        slim=[{k:v for k,v in r.items()if k!='content'}for r in rows]
        publish(f,dict(cfg=cfg,rows=rows,table=table(f.with_suffix('.csv'),slim),digest=digest(rows),
                    seconds=monotonic()-tic,utc=utc()))
    v=read(f)
    assert v['cfg']==cfg and v['digest']==digest(v['rows'])and v['table']==sha(f.with_suffix('.csv'))
    return v['rows']


def headings():return saved(TOPIC)
def outputs():return saved(TEXT)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('prepare',TOPIC,'terms',TEXT,'finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage in (TOPIC,TEXT):
        assert a.physical is not None
        launch(a.stage,a.physical)
    elif a.stage=='prepare':launch(TOPIC,only=True)
    elif a.stage=='terms':
        print(utc(),Counter((r['arm'],bool(r['topic']))for r in headings()))
        launch(TEXT,only=True)
    else:print(utc(),Counter((r['arm'],bool(r['terms']))for r in outputs()))
