"""Search article passages and timely news summaries together. No selected metric enters the text reader."""
from value_clueorder import (np,Path,TASKS,SEED,SEEDS,sha,digest,read,publish,utc,ArgumentParser,
    lru_cache,Counter,re,SPEC,vi,info,eligible,prior,LATER,FOUNDATION,TURN,VALID,CHECK,CLOSE,
    FINAL,part,offset,TRAIN,BASE,DEPOT,FOLDER,STORE,NAME,PUBLIC,FIELD,DECLINE,baseline,
    FIXED,HIST,DUAL,WHOLE,THEME,CLAUSE,checkpoint,canonical,path,table,monotonic)
from value_daylookup import (TEST,value_bench,LIMIT_CHARS,REVISION,SYSTEM,portion,protocols,encode,plan,
    lookup,query,file,meta,batch,article,write_file,SimpleNamespace,PRESET,PROPOSE)
import value_wirepages as news
import value_daylookup,value_clueorder

PHRASE='rewrite'
TOPIC='topic'
QUOTE='wording'
BOTH='combined'
TEXT=(TOPIC,QUOTE,BOTH)
ISSUER='contracts'
NEWS_LIMIT='one strongest report or cited summary, same 880 character limit'
CODE='B query terms only, no task question prefixed'


def phrase(item):
    if item['status']not in (PUBLIC,FIELD):return {k:''for k in TEXT}
    a,b=item['topic'],item['phrase']
    assert a and b and a.casefold()!=b.casefold()
    return {TOPIC:query(a),QUOTE:query(b),BOTH:query(a+'. '+b)}


def tag(role,word):return role+'_'+word


def requests(label,t,s):
    assert s==FOUNDATION and label==ISSUER
    items=baseline()[t]
    z=info(t,s);out=[]
    for uid in z['ids']:
        v=items.get(str(uid),{}).get(NAME,dict(status=DECLINE))
        out.append(phrase(v))
    assert set(items)==set(str(z['ids'][j])for j in offset(t,TURN))
    return out


def config(label,s):
    assert label==ISSUER and s==FOUNDATION
    return protocols(label,s,TEXT,[sha(Path(__file__)),sha(path(TURN)),sha(Path(value_clueorder.__file__))])|dict(terms=CODE)


def base(label,s):return FOLDER/'joint'/label/s
def mark(label,s):return base(label,s)/'images.json'
def files(label,s,t):return base(label,s)/(t+'.json'),STORE/'joint'/label/s/(t+'.npz')


def settings(label,s,spec):
    return dict(cfg=spec(label,s),shelf=sha(meta(portion(s))),pool=sha(news.VECTORS),
       asks=sha(file(label,s)),vectors=sha(checkpoint(label,s)),channel=NEWS_LIMIT,
       compiler=sha(Path(__file__)),collector=sha(Path(news.__file__)),horizon=news.HORIZON)


def merge(a,b):
    assert a['match'].shape==b['page'].shape
    flag=news.replaces(a['match'],a['strength'],b['page'],b['page_sim'])
    take=np.where(flag,b['page'],a['match'])
    stamp=np.where(flag,b['page_at'],a['stamp'])
    assert np.all(stamp<a['times'][:,None]) and np.array_equal(stamp>0,take>=0)
    assert not (take[a['requests']=='']>=0).any()
    return a|b|dict(news=flag,take=take,when=stamp,cost=a['scans']+b['page_count'])


def find(t,s,series,vec,arms):
    old=batch(t,s,series,vec,arms)
    recent=news.search(old['requests'],old['times'],vec,*news.corpus(),news.matrix())
    return merge(old,recent)


def summary(t,h):
    result=[]
    for j,k in enumerate(h['actions']):
        result.append(dict(task=t,option=str(k),times=len(h['ids']),orders=int((h['requests'][:,j]!='').sum()),
           original=int((h['match'][:,j]>=0).sum()),new=int((h['page'][:,j]>=0).sum()),
           chosen=int(h['news'][:,j].sum()),delivered=int((h['take'][:,j]>=0).sum()),
           candidates=int(h['cost'][:,j].sum())))
    return result


def scan(label,s,spec,maker):
    f=mark(label,s);tic=monotonic();cfg=settings(label,s,spec)
    if not f.exists():
        tasks,vec=lookup(label,s,spec,maker)
        stamps={};stats=[]
        for t in TASKS:
            g,p=files(label,s,t)
            if not g.exists():
                h=find(t,s,tasks[t],vec,cfg['cfg']['labels'])
                write_file(p,h)
                publish(g,dict(cfg=cfg,table=summary(t,h),data=sha(p)))
            v=read(g);assert v['cfg']==cfg and v['data']==sha(p)
            stamps[t]=sha(g);stats+=v['table']
            print(utc(),t,round(monotonic()-tic,1),flush=True)
        publish(f,dict(cfg=cfg,files=stamps,table=table(f.with_suffix('.csv'),stats),
               seconds=monotonic()-tic,utc=utc()))
    d=read(f)
    assert d['cfg']==cfg and d['table']==sha(f.with_suffix('.csv'))


def data(label,s,t,spec):
    g,p=files(label,s,t)
    d=read(mark(label,s))
    assert d['cfg']==settings(label,s,spec) and sha(g)==d['files'][t] and read(g)['data']==sha(p)
    with np.load(p,allow_pickle=False)as h:return dict(h)


def doc(h,i,j):
    k=int(h['take'][i,j])
    assert k>=0
    return news.return_(k)if h['news'][i,j]else article(k)


def assemble(z,h,mask=None,use_body=True):
    np.testing.assert_equal(z['ids'],h['ids'])
    np.testing.assert_equal(z['times'],h['times'])
    rows=[]
    for i,uid in enumerate(z['ids']):
        docs={}
        for j,key in enumerate(h['actions']):
            if h['take'][i,j]<0 or (mask is not None and not mask[i,j]):continue
            b=doc(h,i,j)
            assert b['ts']==h['when'][i,j]<z['times'][i]
            if not use_body:b.pop('excerpt')
            docs[str(key)]=b
        rows.append(dict(id=str(uid),cut=int(z['times'][i]),start=int(z['start'][i]),end=int(z['end'][i]),docs=docs))
    return rows


def reading(label,s,v):
    return dict(input=sha(mark(label,s)),code=sha(Path(__file__)),grader=sha(Path(value_bench.__file__)),
       seeds=list(SEEDS),seed=SEED,system=digest(SYSTEM),version=v,model=REVISION,
       temperature=0.,top_p=1.,output=1,length=LIMIT_CHARS)


def reader(label):return FOLDER/'reading'/label
def score(label,s,v=TEST):return value_bench.key_(reader(label),s,v)


def judge(label,s,spec,physical=None):
    args=SimpleNamespace(physical=physical,inspect=physical is None)
    def supplier(t,s):return assemble(info(t,s),data(label,s,t,spec))
    value_bench.run(args,[s],[TEST],reader(label),lambda s,v:reading(label,s,v),supplier)


def values(label,s,t,spec):
    h=data(label,s,t,spec)
    g=score(label,s)
    p=g.parent/(t+'.json');d=read(g);v=read(p)
    assert d['cfg']==reading(label,s,TEST)==v['cfg'] and d['files'][t]==sha(p)
    assert v['sha']==digest([v['claims'],v['scores']])
    np.testing.assert_equal(h['ids'],v['ids'])
    n,m=h['take'].shape
    z=np.zeros((n,m,2*len(SPEC[t]['classes'])+2))
    tok=np.full((n,m),'',dtype='U64')
    for i,row in enumerate(v['claims']):
        for j,k in enumerate(h['actions']):
            if k in row:
                tok[i,j]=row[k];z[i,j]=v['scores'][row[k]]
    mask=h['take']>=0
    np.testing.assert_equal(tok!='',mask)
    np.testing.assert_allclose(z.sum(-1),mask.astype(float),atol=1.e-8)
    return dict(stamp=h['when'],match=h['take'],rating=z,key=tok,news=h['news'])


def execute(action,label,s,spec,maker,physical):
    assert (action in ('encode','read'))==(physical is not None)
    if action=='prepare':plan(label,s,spec,maker)
    elif action=='encode':encode(label,s,spec,maker,physical)
    elif action=='search':scan(label,s,spec,maker)
    else:
        assert action in ('inspect','read')
        judge(label,s,spec,physical)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','encode','search','inspect','read'))
    parser.add_argument('--physical',type=int,choices=[0,1])
    r=parser.parse_args()
    execute(r.action,ISSUER,FOUNDATION,config,requests,r.physical)
