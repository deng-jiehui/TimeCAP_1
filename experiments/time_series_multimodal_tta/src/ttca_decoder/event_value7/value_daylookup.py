"""Use only the dated, approved body index. Identical single-passage budget for all policies."""
from value_daydraft import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,write_file,TRAIN,CLOSE,
    SEAL,eligible,MEAN,mark,result,pick,PRIMARY,PRIOR,rows,bank,slice_,FULL,SAME,DEFAULT,BROAD,
    REDACT,choose,forecast,normal,VAULT,HOME,CONTROL,VERSION,select,partition,dates,MAXIMUM,MIN,
    TICK,TOP,ALWAYS,PRICES,learned,tariff,agenda,INTAKE,FILE,SIGN,SUBJECT,library,source,items,
    WIRE,TOKEN,records,INVENTORY,signature,split,paragraphs,edition,materials,storage,vi,canonical,META,DB,
    datetime,timezone,re,json,gzip,sqlite3,TITLE,RELEASE,FILES,PROOF,LOCATION,TIMES,MAXAGE,
    slots,index,support,text,relevant,meta,vectors)
from value_clippingask import (SYSTEM,REVISION,LIMIT,prepare,write,jobs_path,done_path,PAID,HIDDEN,MOVED)
from value_countertopic import request
from value_casebook import CONTRACT,frequency
from value_index import query
from value_inquiry import fetch
import value_linebook,value_casebook,value_countertopic,value_signalbook,value_index
from value_daydraft import (TASK,BASE,DEPOT,FOUNDATION,LATER,FINAL,GROUPS,EARLY,PROMISE,OFFER,NONE,LENGTH,
    MAXLINE,RULES,portion,locations,info,history,context,generate,interface,invoke,decode,present,finalize,first)
import value_daydraft
import value_bench
from value_bench import TEST
from value_passagebank import CEILING
from contextlib import contextmanager
from types import SimpleNamespace

FIXED='subject'
HIST='summary'
DUAL='classes'
STATIC=(FIXED,HIST,DUAL)
THEME='theme'
CLAUSE='wording'
WHOLE='whole'
ACTS=(WHOLE,THEME,CLAUSE)
PRESET='preset'
PROPOSE='open'
LIMIT_CHARS=880
PREFIX='date_query_'
TIME='strictly before forecasting cutoff; duplicated content once, most recent eligible timestamp'
METHOD='top cosine between the common embedding of the submitted request and a complete body passage'


def routine(t,z,i):
    q=SPEC[t]['question']
    j,k=z['b'][i],z['a'][i]
    names=SPEC[t]['classes']
    a,b=names[j],names[k]
    return {FIXED:query(q),HIST:query(q+' '+history(z,i)),
            DUAL:query(q+' Distinguishing '+a+' from '+b+'. '+CONTRACT[frequency(t)])}


def written(t,u):
    lead=SPEC[t]['question']+' '
    if u['status']!='ok':return {k:''for k in ACTS}
    a,b=u['topic'],u['phrase']
    return {WHOLE:query(lead+a+'. '+b),THEME:query(lead+a),CLAUSE:query(lead+b)}


def programs(plan,t,s):
    z=info(t,s)
    if plan==PRESET:return [routine(t,z,i)for i in range(len(z['ids']))]
    if plan==PROPOSE:
        assert s==FOUNDATION
        d=first()[t]
        return [written(t,d[str(uid)][OFFER])for uid in z['ids']]
    raise KeyError(plan)


def protocols(label,s,arms,parents):
    return dict(method=sha(Path(__file__)),query=sha(Path(value_daydraft.__file__)),
            seed=SEED,seeds=list(SEEDS),files=parents,stage=s,labels=list(arms),
            name=label,setup=interface(s),encoder=vi.EMB.name,return_limit=LIMIT_CHARS,
            time=TIME,ranking=METHOD)


def schema(label,s):
    if label==PRESET:return protocols(label,s,STATIC,[])
    if label==PROPOSE and s==FOUNDATION:return protocols(label,s,ACTS,[sha(PROMISE)])
    raise KeyError((label,s))


def root(label,s):return BASE/'index'/label/s
def file(label,s):return root(label,s)/'queries.json'
def tag(label,s):return PREFIX+label+'_'+s
def checkpoint(label,s):return META/(tag(label,s)+'.json')


def plan(label,s,spec,maker):
    f=file(label,s);cfg=spec(label,s);tic=monotonic()
    if not f.exists():
        registration={}
        for t in TASKS:
            z=info(t,s)
            proposals=maker(label,t,s)if t in eligible()else [
                {k:''for k in cfg['labels']}for uid in z['ids']]
            assert len(proposals)==len(z['ids'])
            assert all(list(x)==cfg['labels']for x in proposals)
            registration[t]=dict(ids=z['ids'].tolist(),work=proposals)
        publish(f,dict(cfg=cfg,items=registration,digest=digest(registration),
               seconds=monotonic()-tic,utc=utc()))
    v=read(f)
    assert v['cfg']==cfg and v['digest']==digest(v['items'])
    return v['items']


def phrases(d):
    return sorted({x for g in d.values()for row in g['work']for x in row.values()if x})


def encode(label,s,spec,maker,physical):
    assert physical in (0,1)
    d=plan(label,s,spec,maker);cfg=spec(label,s)|dict(plan=sha(file(label,s)))
    with storage():vi.ingest(tag(label,s),phrases(d),physical,cfg)


def lookup(label,s,spec,maker):
    d=plan(label,s,spec,maker);cfg=spec(label,s)|dict(plan=sha(file(label,s)))
    return d,fetch(tag(label,s),phrases(d),cfg)


def highest(matrix,queries):
    score=matrix@queries.T
    a=score.argmax(0)
    return a,score[a,np.arange(len(a))]


def batch(t,s,d,map_,arms):
    z=info(t,s)
    np.testing.assert_equal(z['ids'],d['ids'])
    g=index();p,j=support(t,portion(s))
    n=len(z['ids']);m=len(arms)
    ids=np.full((n,m),-1,np.int32)
    times=np.zeros((n,m),np.int64)
    count=np.zeros((n,m),np.int32);avail=np.zeros(n,np.int32)
    score=np.zeros((n,m),np.float32);request_=np.full((n,m),'',dtype='U64')
    size=np.zeros((n,m),np.int32)
    if t in eligible():
        ref,x=vectors(portion(s))
        for i,(k,item)in enumerate(zip(z['source'],d['work'],strict=True)):
            assert list(item)==list(arms)
            use=np.array([ii for ii,v in enumerate(item.values())if v],int)
            idx=j[p[k]:p[k+1]]
            _,sel=np.unique(g['key'][idx],return_index=True)
            ix=idx[np.sort(sel)];avail[i]=len(ix)
            if not len(use):continue
            keys=[vi.signature(item[arms[a]])for a in use]
            size[i,use]=[len(item[arms[a]].split())for a in use]
            request_[i,use]=keys
            if not len(ix):continue
            at=g['issued'][g['owner'][ix]]
            assert np.all(at<z['times'][i])and (np.diff(at)<=0).all()
            bb=ref[g['key'][ix]]
            assert (bb>=0).all()
            best,sim=highest(x[bb],np.stack([map_[key]for key in keys]))
            ids[i,use]=ix[best];times[i,use]=at[best]
            score[i,use]=sim;count[i,use]=len(ix)
    assert np.array_equal(ids>=0,(request_!='')&(avail[:,None]>0))
    assert np.array_equal(count>0,ids>=0)and np.all(times<z['times'][:,None])
    return dict(ids=z['ids'],times=z['times'],actions=list(arms),match=ids,stamp=times,
                offered=avail,scans=count,strength=score,requests=request_,words=size)


def summary(t,v):
    return [dict(task=t,action=k,cases=len(v['ids']),submitted=int(np.sum(v['requests'][:,j]!='')),
              received=int(np.sum(v['match'][:,j]>=0)),candidates=int(v['scans'][:,j].sum()),
              words=int(v['words'][:,j].sum()))for j,k in enumerate(v['actions'])]


def search_paths(label,t,s):return root(label,s)/(t+'.json'),DEPOT/'index'/label/s/(t+'.npz')
def search_for(label,s):return root(label,s)/'delivered.json'


def returning(label,s,spec):
    return spec(label,s)|dict(index=sha(meta(portion(s))),vectors=sha(checkpoint(label,s)),requests=sha(file(label,s)))


def search(label,s,spec,maker):
    f=search_for(label,s);tic=monotonic();cfg=returning(label,s,spec)
    if not f.exists():
        d,v=lookup(label,s,spec,maker)
        files={};report=[]
        for t in TASKS:
            h,p=search_paths(label,t,s)
            if not h.exists():
                q=batch(t,s,d[t],v,cfg['labels'])
                write_file(p,q)
                publish(h,dict(cfg=cfg,file=sha(p),table=summary(t,q)))
            u=read(h)
            assert u['cfg']==cfg and u['file']==sha(p)
            files[t]=sha(h);report+=u['table']
            print(t,round(monotonic()-tic,1),flush=True)
        publish(f,dict(cfg=cfg,files=files,table=table(f.with_suffix('.csv'),report),seconds=monotonic()-tic,utc=utc()))
    r=read(f)
    assert r['cfg']==cfg and r['table']==sha(f.with_suffix('.csv'))


def trace(label,t,s,spec=schema):
    a=read(search_for(label,s));f,p=search_paths(label,t,s)
    assert a['cfg']==returning(label,s,spec)and a['files'][t]==sha(f)and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as h:return dict(h)


def article(j):
    d=index();i=int(d['owner'][j]);a,b=edition(i)
    l=int(d['low'][j]);r=int(d['high'][j]);at=int(d['issued'][i])
    assert 0<=l<r<=len(b)and r-l<=CEILING<=LIMIT_CHARS
    # Same context expansion rule for any supplier. No mixing of pages or issuances.
    start=max(0,min(l-(LIMIT_CHARS-r+l)//2,len(b)-LIMIT_CHARS))
    end=min(start+LIMIT_CHARS,len(b))
    assert start<=l<r<=end
    return dict(ts=at,issuer=str(d['sender'][i]),headline=a,excerpt=b[start:end])


def assemble(t,s,h):
    z=info(t,s);out=[]
    np.testing.assert_equal(h['ids'],z['ids'])
    for i,uid in enumerate(z['ids']):
        docs={str(k):article(int(j))for k,j in zip(h['actions'],h['match'][i],strict=True)if j>=0}
        out.append(dict(id=str(uid),cut=int(z['times'][i]),start=int(z['start'][i]),end=int(z['end'][i]),docs=docs))
    return out


def judge_root(label):return BASE/'reader'/label
def scores_file(label,s):return value_bench.key_(judge_root(label),s,TEST)


def judge_spec(label,s):
    return dict(cache=sha(Path(value_bench.__file__)),service=sha(Path(__file__)),
         responses=sha(search_for(label,s)),classifier=REVISION,system=digest(SYSTEM),
         seeds=list(SEEDS),seed=SEED,temperature=0.,top_p=1.,output=1,sequence=LIMIT_CHARS,kind=TEST)


def judge(label,s,spec,physical=None):
    if physical is not None:assert physical in (0,1)
    args=SimpleNamespace(physical=physical,inspect=physical is None)
    def config(s,v):return judge_spec(label,s)
    def get(t,s):return assemble(t,s,trace(label,t,s,spec))
    value_bench.run(args,[s],[TEST],judge_root(label),config,get)


def ratings(label,t,s):
    f=scores_file(label,s);m=read(f);p=f.parent/(t+'.json')
    g=read(p)
    assert m['cfg']==g['cfg']==judge_spec(label,s)and m['files'][t]==sha(p)
    assert digest([g['claims'],g['scores']])==g['sha']
    np.testing.assert_equal(info(t,s)['ids'],g['ids'])
    return [{k:np.array(g['scores'][v])for k,v in r.items()}for r in g['claims']]


def dispatch(q,spec,maker):
    stage=q.stage;label=q.plan
    if q.action=='prepare':
        d=plan(label,stage,spec,maker)
        print(q.plan,q.stage,len(phrases(d)))
    elif q.action=='encode':encode(label,stage,spec,maker,q.physical)
    elif q.action=='search':search(label,stage,spec,maker)
    elif q.action=='inspect':judge(label,stage,spec)
    else:
        assert q.action=='read'and q.physical in (0,1)
        judge(label,stage,spec,q.physical)


def options(plans,stages):
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('plan',choices=plans)
    cli.add_argument('stage',choices=stages)
    cli.add_argument('action',choices=('prepare','encode','search','inspect','read'))
    cli.add_argument('--physical',type=int,choices=[0,1])
    return cli.parse_args()


if __name__=='__main__':
    p=options((PRESET,PROPOSE),GROUPS)
    dispatch(p,schema,programs)
