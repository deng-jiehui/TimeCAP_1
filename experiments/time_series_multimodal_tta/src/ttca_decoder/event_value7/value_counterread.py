"""Closest-field writer and same-cost public word lookup, with a frozen vocabulary for the machine."""
from value_countersplit import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,
    re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,PAPER,CLOCKS,get,ZONE,KEEP,
    fields,folder,eligible,prior,combine,TRAIN,CLOSE,EARLY,ORDER,PUBLIC,ASSETS,PEER,SPEC,digest,
    TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,MIN,REVISION,SYSTEM,LIMIT,DESCRIPTION,frequency,HOME,
    PREVIOUS,PLAN,MENU,menu,request,WORDS,RECEIPTS,STANDARD,POLICIES,ADD,extra,merged,SEALED)
from value_topicbank import (vi,storage,signature,META,NARRATOR,ask,describe,receipts,archive)
from value_topicmore import records
import value_measurelines,value_topicbank,value_countersplit,value_topicmore

EXP='measured_questions'
VECTOR=META/(EXP+'.json')
VIEW=HOME/'equivalent.json'
EXTEND=HOME/'outside'
STORE=KEEP/'outside'


def wording(r):
    k=r['kind']
    if k==PAPER:return describe(k,r['word'])
    return NARRATOR[k]+': '+r['meaning']


def strings():
    labels=set(wording(r)for t in TASKS if t in eligible()for r in fields(t)[0])
    for r in menu()+extra()['rows']:
        if r['topic']:labels.add(ask(r['kind'],r['topic']))
    return sorted(labels)


def spec():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),questions=sha(MENU),extend=sha(ADD),
        statements=sha(folder(0)/'complete.json'),model=vi.EMB.name,
        dependencies=[sha(Path(m.__file__))for m in
             (value_measurelines,value_countersplit,value_topicbank,value_topicmore)])


def encode(physical):
    assert physical in (0,1)
    # The common loader insists on RTX 3090, UUID and physical 0/1 to visible logical 2/3 mapping.
    with storage():vi.ingest(EXP,strings(),physical,spec())


def closest(vec,t,k,topic):
    h=vec[signature(ask(k,topic))]
    keys=[r for r in fields(t)[0]if r['kind']==k]
    x=np.vstack([vec[signature(wording(r))]for r in keys])
    scores=x.astype(float)@h
    ids=np.argsort(-scores,kind='stable')[:2]
    return [keys[i]['word']for i in ids],scores[ids].tolist()


@lru_cache(1)
def linked():
    cfg=spec()|dict(terms=sha(SEALED),vectors=sha(VECTOR))
    if not VIEW.exists():
        tic=monotonic()
        assert read(VECTOR)['spec']['training']==spec()
        with storage():vec=vi.check_vectors(strings(),VECTOR)
        rows=[]
        for r in merged():
            near,sim=closest(vec,r['t'],r['kind'],r['topic'])if r['topic']else([],[])
            rows.append(r|dict(near=near,scores=sim))
        publish(VIEW,dict(cfg=cfg,rows=rows,table=table(VIEW.with_suffix('.csv'),rows),
                  checksum=digest(rows),seconds=monotonic()-tic,utc=utc()))
    m=read(VIEW)
    assert m['cfg']==cfg and m['checksum']==digest(m['rows'])and m['table']==sha(VIEW.with_suffix('.csv'))
    return m['rows']


def supplement(t):
    old={x['word']for x in fields(t)[0]if x['kind']==PAPER}
    desired={w for r in linked()if r['t']==t and r['kind']==PAPER for w in r['terms']}
    return sorted(desired-old)


def missing(t,lag,terms):
    names,d=records(t)if not lag else archive(t,lag)
    index={name:j for j,(k,name) in enumerate(names)if k==PAPER}
    new=sorted(set(terms)-set(index))
    u={}
    if new:
        b,_=receipts(t,[(PAPER,w)for w in new],lag)
        u={w:b['value'][:,j]for j,w in enumerate(new)}
    x=np.column_stack([d['value'][:,index[w]]if w in index else u[w]for w in terms])
    return x,len(new)


def file(t,lag):return STORE/str(lag)/(t+'.npz')


@lru_cache(2)
def lookup(lag):
    assert lag in CLOCKS
    f=EXTEND/str(lag)/'complete.json'
    cfg=spec()|dict(joined=sha(VIEW),lag=lag,old=sha(folder(lag)/'complete.json'))
    if not f.exists():
        tic=monotonic();files={};total=0
        for t in TASKS:
            if t not in eligible():continue
            add=supplement(t)
            if not add:continue
            p=f.parent/(t+'.json')
            if not p.exists():
                x,number=missing(t,lag,add)
                write_file(file(t,lag),dict(x=x))
                publish(p,dict(cfg=cfg,hash=sha(file(t,lag)),extra=add,new=number))
            m=read(p)
            assert m['cfg']==cfg and m['extra']==add and m['hash']==sha(file(t,lag))
            total+=m['new']
            files[t]=sha(p)
        publish(f,dict(cfg=cfg,files=files,new=total,seconds=monotonic()-tic,utc=utc()))
    r=read(f)
    assert r['cfg']==cfg
    return r


@lru_cache(14)
def items(t,lag=0):
    k,d=fields(t,lag)
    x=d['value']
    meta=lookup(lag)
    names=[(r['kind'],r['word'])for r in k]
    if t in meta['files']:
        p=EXTEND/str(lag)/(t+'.json')
        assert sha(p)==meta['files'][t]and read(p)['hash']==sha(file(t,lag))
        extra=read(p)['extra']
        with np.load(file(t,lag),allow_pickle=False)as u:y=u['x']
        i=next(i for i,r in enumerate(k)if r['kind']==PAPER)
        assert np.all(np.isfinite(y)==(d['bill'][:,i:i+1]>0))
        x=np.column_stack([x,y])
        names.extend((PAPER,w)for w in extra)
    assert len(set(names))==len(names)==x.shape[1]
    return names,x


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('job',choices=('encode','link','acquire'))
    p.add_argument('--physical',type=int,choices=(0,1))
    p.add_argument('--delay',type=int,choices=CLOCKS,default=0)
    a=p.parse_args()
    if a.job=='encode':encode(a.physical)
    if a.job=='link':print(utc(),len(linked()))
    if a.job=='acquire':
        for t_ in TASKS:
            if t_ in eligible():items(t_,a.delay)
        print(utc(),lookup(a.delay)['new'])
