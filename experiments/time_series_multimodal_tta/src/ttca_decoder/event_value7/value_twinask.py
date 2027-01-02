"""Request an event topic, then write terms that distinguish the intended report from a lookalike."""
from value_eventsense import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,SECTION,INPUT,NEW,archive,Counter,memory,base,original,resolved,
    text,SUPPORT,LOW,SYSTEM as PAST,DIRECTIONS,curriculum)
from value_wirelearn import (TOPIC,TEXT,FACTOR,LEVELS,SCHEME,STATS,BOTH,NO_TOPIC,NO_WORD,NEITHER,
    SHUFFLED,FLIPPED,EXTRA,PAID,HIDDEN,MOVED,MOTIVE,prepare,write,jobs_path,done_path,vi,query,
    eligible,plan,intro,signature,storage,META,REVISION,LIMIT,clean)
import value_eventsense as learn
import re


from value_twincases import FIT,ROOT,snapshot
from value_senseask import earlier,matrix,phrase,shown,NEAR,features,documents
import value_twincases,value_senseask

ROOM=ROOT/'lessons'
MAIN=ROOM/'topics.json'
SIGN=ROOM/'contrasts.json'
KEY={TOPIC:'twin_idea',TEXT:'twin_separate'}
GUIDE=('An archive of external reports was tested on earlier days. For each pair, the two previous '
       'forecast probability distributions were matched at the same forecast lead, but one day '
       'ended in the FIRST outcome and one in the other outcome. We checked each measurement after '
       'removing what the forecast already predicted. No new day is visible. We can also decline '
       'the search now or keep the original forecast after reading.')
ASK=('Give one specific event or development worth verifying to challenge the prediction. You may '
      'revise or replace the old topic. Do not predict the answer. Use 2 to 16 English words only, '
      'or STOP if no convincing question.')
REVISE=('Specify the unusually HIGHER or LOWER reading that would support the FIRST outcome. Write '
      'search terms for the intended reading and distinguish a tempting alternative that checks '
      'something else. Use 2 to 14 words per search. You can use NONE for no alternative. Return '
      'only HIGHER or LOWER followed by terms, a vertical bar, and the alternative. Format: '
      'HIGHER keywords for intended reading | keywords for lookalike. Write STOP to decline.')


def pair_stats(t,r):
    h=snapshot(t);ix=matrix(t,r['a'],r['b'])[:,0]
    return np.column_stack([np.array(h[k][j])[ix]for k in ('first','next')
                                  for j in ('win','loss','concordance','n')])


def direction_score(t,r):
    z=pair_stats(t,r)
    a,b=z[:,2],z[:,6]
    return np.sign(a)*np.minimum(abs(a),abs(b))*(a*b>0)


def history(t,r):
    h=snapshot(t);ix=matrix(t,r['a'],r['b'])
    return np.stack([np.array(h[j])[ix]for j in ('gain','fixed','harmed','seen')],axis=-1)


def statement(t,r,slot,k):
    prior=earlier()[t,int(slot)]['topic']
    lines=[*intro(t,r),GUIDE,'Prior idea: '+(prior or 'passed')+'.',
        'Two periods. Each code counts pairs with a HIGHER / LOWER measurement on the FIRST outcome '
        'day. Ties ignored. ? means no feedback shown. A consistent pattern could be useful but '
        'small counts and repeated signals can mislead. Only choose a relevant mechanism.']
    stats=shown(pair_stats(t,r),k)
    current=''
    for j,v in enumerate(curriculum()[t]['fields']):
        if current!=v['source']:
            current=v['source']
            lines.append('Reported in '+current+':')
        a,b,_,_,c,d,_,_=stats[j]
        msg='?'if k==HIDDEN else f'{int(a)}/{int(b)} {int(c)}/{int(d)}'
        lines.append(v['metric']+' '+msg)
    return '\n'.join(lines+[ASK])


def number(v):
    g,f,h,n=v
    return f'{int(n)} {g:+.2f} {f:.1f}/{h:.1f}'


def second(v,mode):
    if not v['topic']:return ''
    t=v['t'];fields=curriculum()[t]['fields'];choices=v['choices']
    lines=[*intro(t,v),GUIDE,'Your current topic: '+v['topic']+'.',
           'These are actual matches. Each tests one condition. In the later historical period only '
           'when a bounded update could change the decision, the record shows: reports received, '
           'total reduction in probability loss (higher better), corrections / mistakes introduced '
           '(averaged across model runs). ? means hidden. A weak match can be declined. A search '
           'will be compared with the whole catalogue and can use original words.']
    scores=shown(history(t,v)[choices],mode)
    for j,i in enumerate(choices):
        info='?'if mode==HIDDEN else 'HIGHER '+number(scores[j,0])+' ; LOWER '+number(scores[j,1])
        lines.append(phrase(fields[i])+' | '+info)
    return '\n'.join(lines+[REVISE])


def first_jobs():
    return {t:{i:{k:statement(t,r,i,k)for k in LEVELS}for i,r in plan(t).items()}for t in TASKS}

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
          temperature=0.,top_p=1.,system=digest(base.SYSTEM),payoff=sha(FIT),library=sha(PAST),previous=sha(value_senseask.SIGN),source=sha(NEW),
          first=sha(MAIN)if step==TEXT else '',step=step,depth=NEAR,levels={k:list(v)for k,v in SCHEME.items()},
          parents=[sha(Path(m.__file__))for m in (original,learn,base,value_twincases,value_senseask)])


@lru_cache(4)
def run(step,physical=None,only=False):
    curriculum();value_twincases.preflight()
    f=jobs_path(ROOM,step)
    batch=prepare(ROOM,step,config(step),first_jobs if step==TOPIC else second_jobs)
    meta=read(f)
    print(utc(),step,meta['size'],meta['distinct'],meta['longest'],flush=True)
    if not only:return write(done_path(ROOM,step),f,batch,config(step),physical)



def interpret(raw):
    pieces=raw.split('|')
    if len(pieces)>2:return 'invalid','','',''
    why,a,d=value_senseask.parse(pieces[0])
    if why!='ok':
        return (why if len(pieces)==1 else 'invalid'),'','',''
    b=''
    if len(pieces)==2 and pieces[1].strip().lower().rstrip('.')!='none':
        tag,b=clean(pieces[1])
        if tag!='ok'or b.lower()==a.lower():return 'invalid','','',''
    return 'ok',a,d,b


@lru_cache(2)
def terms(step):
    replies=run(step);out=set()
    for t in TASKS:
        for d in replies[t].values():
            for raw in d.values():
                if step==TOPIC:words=[clean(raw)[1]]
                else:
                    _,a,_,b=interpret(raw)
                    words=[a,b]
                out.update(query(s,2)for s in words if s)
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



def contrast(v,a,b=None):
    # Embedding retrieval is performed on the intended minus lookalike description.
    scores=v@a if b is None else v@(a-b)
    return np.argsort(-scores,kind='stable')[:NEAR].tolist()


def search(t,step,words,avoid=''):
    if not words:return []
    def vec(q):return vectors(step)[signature(query(q,2))].astype(float)
    return contrast(features(t,step),vec(words),vec(avoid)if avoid else None)


def numerical(t,r):
    u=abs(direction_score(t,r))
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
        t=v['t']
        for arm,(first,k)in SCHEME.items():
            if first!=v['mode']:continue
            q=replies[t][str(v['slot'])]
            raw=q.get(arm,'')
            why,s,d,b=interpret(raw)if arm in q else ('no_topic','','','')
            j=search(t,TEXT,s,b)
            single=search(t,TEXT,s)
            idx=int(matrix(t,v['a'],v['b'])[j[0],DIRECTIONS.index(d)])if j else -1
            yield v|dict(arm=arm,word_mode=k,query=raw,outcome=why,keywords=s,direction=d,avoid=b,
                 order=j,single=single,selected=idx,matched=phrase(curriculum()[t]['fields'][j[0]])if j else '')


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
