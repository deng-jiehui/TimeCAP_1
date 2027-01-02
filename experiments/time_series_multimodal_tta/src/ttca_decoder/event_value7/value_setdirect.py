"""Independent non-generative translation for the same research topic and service."""
from value_setrevise import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,Counter,defaultdict,digest,COLUMNS,POINT,WX,GROUP,CONTRACT,PAPER,ROOT,FIRST,FIELDS,
    plan,valid,BASELINE,collect,lookup,identifier,services,mechanical,earlier,TRUE,ABSENT,SHIFT,ARMS,
    INDEX,rows)
from value_incrementask import vi,storage,signature,META
import value_setrevise,value_sethistory,value_index

AREA=ROOT/'semantic'
MANIFEST=AREA/'dictionary.json'
TAG='conditional_questions'
TENSOR=META/(TAG+'.json')
DONE=AREA/'paired.json'
INSTRUCT='Instruct: Retrieve the statistic on the same collection of records closest to this question.\nQuery: '
NARRATOR={POINT:'regional forecast stations',WX:'regional observation stations',GROUP:'sector funds',
           CONTRACT:'equity futures series',PAPER:'recent publications'}
MEASURE={'max':'maximum','min':'minimum','range':'range','std':'standard deviation','mean':'average'}
VOCAB={'age':'hours since available','distance':'km to center','rh':'relative humidity',
    'peakrh':'peak relative humidity','coverage':'fraction covered','reports':'number of snapshots',
    'chance':'average precipitation probability','peakchance':'maximum precipitation probability',
    'peakamount':'largest upper precipitation amount','low':'lower precipitation amount',
    'high':'upper precipitation amount','spread':'precipitation amount uncertainty',
    'temp':'temperature','peakrain':'maximum rain mention','peakthunder':'maximum thunder mention',
    'peaksnow':'maximum snow mention','dewspread':'temperature minus dewpoint','windx':'eastward wind',
    'windy':'northward wind','gust':'wind gust excess','spreadchange':'dewpoint spread change',
    'tempchange':'temperature change','pressurechange':'pressure change','mixed':'mixed precipitation',
    'move':'change since cash open','early':'change before the last hour','late':'late half hour change',
    'middle':'previous half hour change','hour':'last hour change','reversal':'late change minus middle change',
    'relative':'change relative to SPY','lateedge':'late change relative to SPY','range':'high minus low',
    'activity':'volume minus recent median','size':'publication token count'}
DIRECT='nearest'
WRITTEN='expression'
VERSIONS=(FIRST,*ARMS)


def explain(field):
    if field.startswith('@'):return 'number of occurrences of the word "'+field[1:]+'" in the body'
    if field.startswith('wet'):return 'rain hours over the past '+field[3:]+' hours'
    if field in VOCAB:return field+' ('+VOCAB[field]+')'
    return field


def definition(name):
    h=lookup(name)
    target=NARRATOR[h.kind]
    if h.op=='rate':
        ((col,symbol,b),)=h.conditions
        assert symbol=='>'and type(b)==float
        return f'Fraction of {target} with {explain(col)} above {b:.6g}.'
    assert not h.conditions
    return f'{MEASURE[h.op].capitalize()} {explain(h.field)} across {target}.'


def raw():
    initial=[r|dict(arm=FIRST,code=identifier(r))for r in collect()]
    return initial+rows()


def text(r):
    return INSTRUCT+NARRATOR[r['kind']]+'. '+r['topic'].strip()


def make():
    requests=raw()
    menus={t:{k:mechanical(t,k)for k in services(t)}for t in TASKS}
    for t in TASKS:
        for g in menus[t].values():assert g and set(g)<=set(earlier(t)[0])
    words=[text(v)for v in requests if valid(v['topic'])=='valid']
    words.extend(definition(c)for s in menus.values()for code in s.values()for c in code)
    return sorted(set(words)),menus


def config():
    return dict(script=sha(Path(__file__)),seed=SEED,initial=sha(BASELINE),revision=sha(INDEX),
            parents=[sha(Path(m.__file__))for m in(value_setrevise,value_sethistory,value_index)],
            encoder=vi.EMB.name)


def material():
    cfg=config()
    if not MANIFEST.exists():
        tic=monotonic();texts,menus=make()
        publish(MANIFEST,dict(spec=cfg,texts=texts,menus=menus,digest=digest([texts,menus]),
                      seconds=monotonic()-tic,utc=utc()))
    d=read(MANIFEST)
    assert d['spec']==cfg and digest([d['texts'],d['menus']])==d['digest']
    return d['texts'],d['menus']


def encode(physical):
    words,_=material()
    assert physical in (0,1)
    # Storage verifies the UUID and RTX 3090 on physical 0/1 via logical 2/3 before loading.
    with storage():vi.ingest(TAG,words,physical,dict(material=sha(MANIFEST)))


def pair(records,menus,vectors):
    def x(u):return vectors[signature(u)]
    vectors_={}
    for r in records:
        code='';score=None;alt=None
        if valid(r['topic'])=='valid':
            k=r['t'],r['kind']
            source=menus[k[0]][k[1]]
            if k not in vectors_:vectors_[k]=np.stack([x(definition(c))for c in source]).astype(float)
            ranked=vectors_[k]@x(text(r))
            choices=np.argsort(-ranked,kind='stable')
            code=source[choices[0]]
            score=float(ranked[choices[0]])
            if len(ranked)>1:alt=float(ranked[choices[1]])
        yield r|dict(nearest=code,score=score,second=alt)


@lru_cache(1)
def paired():
    words,menus=material()
    cfg=dict(source=sha(MANIFEST),vectors=sha(TENSOR))
    if not DONE.exists():
        tic=monotonic()
        assert read(TENSOR)['spec']['training']==dict(material=sha(MANIFEST))
        with storage():vec=vi.check_vectors(words,TENSOR)
        data=list(pair(raw(),menus,vec))
        publish(DONE,dict(spec=cfg,table=table(DONE.with_suffix('.csv'),data),rows=data,
                       hash=digest(data),seconds=monotonic()-tic,utc=utc()))
    d=read(DONE)
    assert d['spec']==cfg and d['hash']==digest(d['rows'])and sha(DONE.with_suffix('.csv'))==d['table']
    return d['rows']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('job',choices=('build','encode','pair'));p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job=='build':print(utc(),len(material()[0]))
    elif a.job=='encode':encode(a.physical)
    else:print(utc(),len(paired()))
