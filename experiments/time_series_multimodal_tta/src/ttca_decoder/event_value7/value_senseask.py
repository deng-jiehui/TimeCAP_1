"""Let the language model revise an unpriced idea using actual older corrections, before evaluation."""
from value_eventsense import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,SECTION,INPUT,NEW,archive,Counter,memory,base,original,resolved,
    text,SUPPORT,LOW,SYSTEM as PAST,DIRECTIONS,curriculum)
from value_wirelearn import (TOPIC,TEXT,FACTOR,LEVELS,SCHEME,STATS,BOTH,NO_TOPIC,NO_WORD,NEITHER,
    SHUFFLED,FLIPPED,EXTRA,PAID,HIDDEN,MOVED,MOTIVE,prepare,write,jobs_path,done_path,vi,query,
    eligible,plan,intro,signature,storage,META,REVISION,LIMIT,clean)
import value_eventsense as learn
import re

ROOM=SECTION/'revisions'
MAIN=ROOM/'subjects.json'
SIGN=ROOM/'searches.json'
KEY={TOPIC:'exception_topic',TEXT:'exception_phrase'}
NEAR=6
GUIDE=('The old retrieval looked for an event without specifying which observation could justify '
       'a correction. The new search reads just one field across matching reporting entities. '
       'Each entity is compared with its own past under a similar baseline forecast. '
       'An unusually high or low value can shift probability toward the FIRST outcome. If no useful '
       'evidence is expected, we can skip the purchase or retain the original forecast.')
ASK=('Invent one narrowly focused, concrete external development to search for before making this '
     'correction. A different idea from the old one is welcome. Consider which plausible condition '
     'could resolve this particular confusion without breaking other decisions. '
     'Output only a free English topic in 2 to 16 words, or STOP if nothing is worth pursuing.')
REVISE=('Write a precise search for an abnormal reading that would favor the FIRST outcome. The '
        'search will return the measurement with closest meaning among the presented matches. '
        'Return HIGHER or LOWER then 2 to 16 free English key words specifying the measurement. '
        'Direction refers to the reading relative to what was already expected. No explanations. '
        'Return STOP if none are defensible.')


@lru_cache(1)
def earlier():
    return {(r['t'],r['slot']):r for r in resolved()if r['arm']==NEITHER}


@lru_cache(72)
def matrix(t,a,b):
    m=curriculum()[t];d=m['actions'];n=len(m['fields'])
    x=np.array([i for i,v in enumerate(d)if v['a']==a and v['b']==b],int).reshape(n,2)
    for j,p in enumerate(x):
        for k,h in enumerate(p):assert d[h]['measure']==j and d[h]['direction']==DIRECTIONS[k]
    return x


def history(t,r):
    s=curriculum()[t]['stats']
    i=matrix(t,r['a'],r['b'])
    return np.stack([np.array(s[k])[i]for k in ('gain','fix','harm')],axis=-1)


def shown(y,mode,axis=0):
    assert mode in LEVELS
    if mode==MOVED:return np.roll(y,max(1,len(y)//2),axis=axis)
    return y


def number(row,mode):
    if mode==HIDDEN:return '?'
    gain,f,h=row
    return f'{gain:+.2f}/{int(f)}/{int(h)}'


def explain(t):
    n=curriculum()[t]['n']
    return (f'Older replay on {n} assigned dates. Format: total reduction in squared probability error '
            '(positive is better) / wrong-to-right votes / right-to-wrong votes. Each date has three '
            'model votes, not three independent dates. ? indicates hidden feedback. No correction gets 0/0/0.')


def phrase(v):
    return v['metric']+' | '+v['source']


def statement(t,r,slot,k):
    h=curriculum()[t]
    prior=earlier()[t,int(slot)]['topic']
    lines=[*intro(t,r),GUIDE,'Previous idea without this feedback: '+(prior or 'passed')+'.',
           explain(t),'Feedback combines the two possible directions, higher and lower. '
           'The next search can choose just one direction.']
    rewards=shown(history(t,r).sum(1),k)
    current=''
    for j,v in enumerate(h['fields']):
        if current!=v['source']:
            current=v['source']
            lines.append('Available from '+current+':')
        lines.append(v['metric']+' '+number(rewards[j],k))
    return '\n'.join(lines+[ASK])


def first_jobs():
    return {t:{i:{k:statement(t,r,i,k)for k in LEVELS}for i,r in plan(t).items()}for t in TASKS}


def second(v,mode):
    if not v['topic']:return ''
    t=v['t'];fields=curriculum()[t]['fields'];choices=v['choices']
    y=history(t,v)[choices];rewards=shown(y,mode)
    lines=[*intro(t,v),GUIDE,'Your proposed topic: '+v['topic']+'.',explain(t),
           'Results are in semantic order. Each line shows the outcome of purchasing one field '
           'and acting only if the returned reading was unusually HIGHER or unusually LOWER. '
           'Prefer corrections with few wrong changes.']
    for j,u in enumerate(choices):
        high,low=[number(val,mode)for val in rewards[j]]
        lines.append(phrase(fields[u])+' | HIGHER '+high+' | LOWER '+low)
    return '\n'.join(lines+[REVISE])


def second_jobs():
    d={t:{i:{}for i in plan(t)}for t in TASKS}
    for v in subjects():
        for arm,(h,k)in SCHEME.items():
            if h!=v['mode']:continue
            content=second(v,k)
            if content:d[v['t']][str(v['slot'])][arm]=content
    return d


def config(step):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),limit=LIMIT,revision=REVISION,
          temperature=0.,top_p=1.,system=digest(base.SYSTEM),payoff=sha(PAST),source=sha(NEW),
          first=sha(MAIN)if step==TEXT else '',step=step,depth=NEAR,levels={k:list(v)for k,v in SCHEME.items()},
          parents=[sha(Path(m.__file__))for m in (original,learn,base)])


@lru_cache(4)
def run(step,physical=None,only=False):
    curriculum()
    f=jobs_path(ROOM,step)
    batch=prepare(ROOM,step,config(step),first_jobs if step==TOPIC else second_jobs)
    meta=read(f)
    print(utc(),step,meta['size'],meta['distinct'],meta['longest'],flush=True)
    if not only:return write(done_path(ROOM,step),f,batch,config(step),physical)


def parse(raw):
    s=' '.join(raw.strip().split())
    if s.lower().rstrip('.')=='stop':return 'stop','',''
    m=re.fullmatch(r'(higher|lower)\b[\s:|,\-]*(.+)',s,re.I)
    if not m:return 'invalid','',''
    why,words=clean(m[2])
    return (why,words,m[1].lower())if why=='ok'else ('invalid','','')


def documents(t):
    return ['Observable condition: '+phrase(v)for v in curriculum()[t]['fields']]


@lru_cache(2)
def terms(step):
    replies=run(step);out=set()
    for t in TASKS:
        if not plan(t):continue
        out.update(documents(t))
        for d in replies[t].values():
            for raw in d.values():
                v=clean(raw)[1]if step==TOPIC else parse(raw)[1]
                if v:out.add(query(v,2))
    return sorted(out)


def cfg(step):
    return config(step)|dict(replies=sha(done_path(ROOM,step)),terms=digest(terms(step)),embedding=vi.EMB.name)


def embed(step,physical):
    assert physical in (0,1)
    # On ustc physical RTX 3090 GPU 0/1 maps to CUDA_VISIBLE_DEVICES=2/3. vi verifies the model and UUID.
    with storage():vi.ingest(KEY[step],terms(step),physical,cfg(step))


@lru_cache(2)
def vectors(step):
    path=META/(KEY[step]+'.json')
    assert read(path)['spec']['training']==cfg(step)
    with storage():return vi.check_vectors(terms(step),path)


@lru_cache(12)
def features(t,step):
    q=vectors(step)
    return np.stack([q[signature(x)]for x in documents(t)]).astype(float)


def search(t,step,words,choices=None):
    v=features(t,step)
    if not words:return []
    q=vectors(step)[signature(query(words,2))].astype(float)
    score=v@q
    ids=np.arange(len(v))if choices is None else np.asarray(choices,int)
    return ids[np.argsort(-score[ids],kind='stable')[:NEAR]].tolist()


def strength(t,r):
    # The mechanical control ranks all fields directly by the very same historical feedback.
    x=history(t,r);gain=x[:,:,0];net=x[:,:,1]-x[:,:,2]
    return np.where((gain>0.)&(net>=0),gain*(1.+net/np.sqrt(x[:,:,1:].sum(-1)+1.)),np.minimum(0.,gain))


def numerical(t,r):
    u=strength(t,r).max(1)
    ranked=np.argsort(-u,kind='stable')
    pos=r['aim']+len(MOTIVE)*int(r['a']>r['b'])
    j=ranked[pos%len(ranked)]
    label=phrase(curriculum()[t]['fields'][j])
    x=features(t,TOPIC);z=x@x[j]
    nearest=[int(j)]+[int(k)for k in np.argsort(-z,kind='stable')if k!=j][:NEAR-1]
    return label,nearest


def propose():
    a=run(TOPIC)
    for t in TASKS:
        for i,r in plan(t).items():
            for mode in (*LEVELS,STATS):
                if mode==STATS:
                    why='numeric';raw='';v,idx=numerical(t,r)
                else:
                    raw=a[t][i][mode];why,v=clean(raw)
                    idx=search(t,TOPIC,v)
                yield r|dict(t=t,slot=int(i),mode=mode,raw=raw,status=why,topic=v,choices=idx)


def finish():
    replies=run(TEXT)
    for v in subjects():
        t=v['t'];choices=v['choices']
        for arm,(first,k)in SCHEME.items():
            if first!=v['mode']:continue
            q=replies[t][str(v['slot'])]
            raw=q.get(arm,'');why,s,d=parse(raw)if arm in q else ('no_topic','','')
            j=search(t,TEXT,s,choices)
            idx=int(matrix(t,v['a'],v['b'])[j[0],DIRECTIONS.index(d)])if j else -1
            yield v|dict(arm=arm,word_mode=k,query=raw,outcome=why,keywords=s,direction=d,
               order=j,selected=idx,matched=phrase(curriculum()[t]['fields'][j[0]])if j else '')


@lru_cache(2)
def subjects(step=TOPIC):
    f=MAIN if step==TOPIC else SIGN
    h=cfg(step)|dict(vectors=sha(META/(KEY[step]+'.json')))
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        tic=monotonic()
        rows=list(propose()if step==TOPIC else finish())
        publish(f,dict(cfg=h,rows=rows,table=table(f.with_suffix('.csv'),rows),digest=digest(rows),
            seconds=monotonic()-tic,utc=utc()))
    x=read(f)
    assert h==x['cfg']and x['table']==sha(f.with_suffix('.csv'))and x['digest']==digest(x['rows'])
    return x['rows']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=(TOPIC,TEXT))
    p.add_argument('stage',choices=('prepare','compute','embed','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage=='prepare':run(a.step,only=True)
    elif a.stage=='compute':
        assert a.physical is not None
        run(a.step,a.physical)
    elif a.stage=='embed':embed(a.step,a.physical)
    else:
        key='status'if a.step==TOPIC else 'outcome'
        print(utc(),Counter((r['arm'if a.step==TEXT else 'mode'],r[key])for r in subjects(a.step)))
