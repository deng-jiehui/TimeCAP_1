"""Count individual observations in each eligible archive. Semantic controls are restricted to an older vocabulary."""
from value_topicterms import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,Counter,defaultdict,digest,re,SPEC,TRAIN,EARLY,ROOT,POINT,WX,GROUP,CONTRACT,PAPER,
    COLUMNS,TYPES,LOCK,REVISION,SYSTEM,LIMIT,prior,combine,eligible,plan,output,fixed,FIELDS,
    TRUE,ABSENT,SHIFT,ARMS,MIN,TOL,ENOUGH,INITIAL,services,earlier,lookup,note,evidence,statements,
    mechanical,AREA,PLAN_,DRAFT,OPEN,ALL,NONCONTENT,PLAIN,proposals,preliminary,TOKEN,BLOCK,WORDS,SEAL,
    COUNT,columns,ledger)
from value_setdirect import vi,storage,signature,META,NARRATOR,explain
from value_sethistory import prefix,eligible_rows,get,news,execute,parse,write_file,CLOSE
from value_setledger import account,FINAL
from value_topiccredit import split_times
import value_topicterms,value_setdirect,value_setquery,value_setledger

BOOK=AREA/'vocabulary.json'
EMBED='directional_analogs'
VEC=META/(EMBED+'.json')
LINK=AREA/'neighbors.json'
ATOMS=AREA/'receipts'
FINISH=ATOMS/'complete.json'
FREQUENT=256
PREFIX='Instruct: Retrieve an observable indicator in the archive related to this topic.\nQuery: '


def glossary(t,k):
    if k!=PAPER:return columns(k)
    r=get(t,k);u=eligible_rows(r,prefix(t))
    src=news()
    df=src['mat'][np.unique(r['position'][u])].getnnz(axis=0)
    ids=[w for w,j in src['terms'].items()if df[j]>0 and w not in BLOCK and w.isalpha()
             and len(w)>=3 and TOKEN.fullmatch(w)]
    return sorted(ids,key=lambda w:(-int(df[src['terms'][w]]),w))[:FREQUENT]


def describe(k,w):
    scope=NARRATOR[k]
    if k==PAPER:return scope+' mentioning '+w
    return scope+': '+explain(w)


def ask(k,topic):
    return PREFIX+NARRATOR[k]+'. '+topic.strip().lower()


def config():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),capacity=COUNT,words=FREQUENT,
        rows=sha(SEAL),index=sha(LOCK),old=sha(FINAL),encoder=vi.EMB.name,
        code=[sha(Path(m.__file__))for m in
         (value_topicterms,value_setdirect,value_setquery,value_setledger)])


@lru_cache(1)
def vocab():
    spec=config()
    if not BOOK.exists():
        tic=monotonic()
        items={t:{k:glossary(t,k)for k in services(t)}for t in TASKS}
        texts=set(describe(k,w)for d in items.values()for k,words in d.items()for w in words)
        texts.update(ask(r['kind'],r['topic'])for r in ledger()if r['topic'])
        z=sorted(texts)
        publish(BOOK,dict(spec=spec,ids=items,texts=z,digest=digest([items,z]),
             seconds=monotonic()-tic,utc=utc()))
    m=read(BOOK)
    assert m['spec']==spec and m['digest']==digest([m['ids'],m['texts']])
    return m['ids'],m['texts']


def encode(physical):
    _,items=vocab();assert physical in (0,1)
    # Before model loading, the encoder checks physical RTX 3090 0/1 against visible logical 2/3 and UUID.
    with storage():vi.ingest(EMBED,items,physical,dict(input=sha(BOOK)))


def top(k,vocabulary,q,vec):
    h=vec[signature(ask(k,q))]
    x=np.vstack([vec[signature(describe(k,w))]for w in vocabulary])
    scores=x.astype(float)@h
    rank=np.argsort(-scores,kind='stable')[:COUNT]
    return [vocabulary[i]for i in rank],scores[rank].tolist()


@lru_cache(1)
def links():
    menu,items=vocab()
    cfg=config()|dict(book=sha(BOOK),vectors=sha(VEC))
    if not LINK.exists():
        tic=monotonic()
        assert read(VEC)['spec']['training']==dict(input=sha(BOOK))
        with storage():vec=vi.check_vectors(items,VEC)
        records=[]
        for r in ledger():
            k,t=r['kind'],r['t'];names=scores=[]
            if r['topic']:names,scores=top(k,menu[t][k],r['topic'],vec)
            records.append(r|dict(direct=names,similarities=scores))
        publish(LINK,dict(spec=cfg,table=table(LINK.with_suffix('.csv'),records),
                    records=records,digest=digest(records),seconds=monotonic()-tic,utc=utc()))
    q=read(LINK)
    assert q['spec']==cfg and q['table']==sha(LINK.with_suffix('.csv'))and q['digest']==digest(q['records'])
    return q['records']


def name(k,w):
    assert (k==PAPER and TOKEN.fullmatch(w))or (k!=PAPER and w in columns(k))
    return k+' mean '+('@'if k==PAPER else '')+w


def pool(t):
    vocabulary=vocab()[0][t]
    choices={k:set(v)for k,v in vocabulary.items()}
    for r in links():
        if r['t']!=t or not r['topic']:continue
        choices[r['kind']].update(r['positive']+r['negative'])
    return [[k,w]for k,v in choices.items()for w in sorted(v)]


def receipts(t,requested,delay=0):
    old,a,_=account(t)
    fetched={v:j for j,v in enumerate(old)}if not delay else {}
    ix=0;parts=[];support={}
    for k,w in requested:
        c=name(k,w)
        if c in fetched:
            j=fetched[c]
            block={v:a[v][:,j]for v in ('available','complete','value')}
            ix+=1
        else:
            q=lookup(c)
            block=execute(t,q,delay)
        assert np.array_equal(block['complete']>0,np.isfinite(block['value']))
        parts.append(block)
        if k in support:np.testing.assert_array_equal(support[k],block['available'])
        else:support[k]=block['available']
    return {k:np.column_stack([d[k]for d in parts])for k in ('value','complete','available')},ix


def materialize(delay=0):
    tic=monotonic();links()
    f=FINISH if not delay else ATOMS/str(delay)/'complete.json'
    cfg=config()|dict(link=sha(LINK),delay=delay)
    if not f.exists():
        files={};total=[]
        for t in TASKS:
            items=pool(t)
            if not items:continue
            p=f.parent/(t+'.json');a=p.with_suffix('.npz')
            if not p.exists():
                d,reused=receipts(t,items,delay)
                write_file(a,d)
                publish(p,dict(spec=cfg,file=sha(a),items=items,reused=reused))
            u=read(p)
            assert u['spec']==cfg and u['items']==items and u['file']==sha(a)
            files[t]=sha(p)
            total.append(dict(task=t,measurements=len(items),reused=u['reused']))
            print(utc(),t,len(items),u['reused'],round(monotonic()-tic,2),flush=True)
        publish(f,dict(spec=cfg,files=files,counts=table(f.with_suffix('.csv'),total),
            seconds=monotonic()-tic,utc=utc()))
    m=read(f)
    assert m['spec']==cfg and m['counts']==sha(f.with_suffix('.csv'))
    return f,m


@lru_cache(14)
def archive(t,delay=0):
    f,m=materialize(delay)
    p=f.parent/(t+'.json');a=p.with_suffix('.npz')
    assert m['files'][t]==sha(p)
    u=read(p)
    assert u['file']==sha(a)and u['spec']==m['spec']
    with np.load(a,allow_pickle=False)as g:return u['items'],dict(g)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=('build','encode','match','acquire'));p.add_argument('--physical',type=int,choices=(0,1))
    p.add_argument('--delay',type=int,default=0,choices=(0,3600))
    a=p.parse_args()
    if a.action=='build':print(utc(),len(vocab()[1]))
    if a.action=='encode':encode(a.physical)
    if a.action=='match':print(utc(),len(links()))
    if a.action=='acquire':materialize(a.delay)
