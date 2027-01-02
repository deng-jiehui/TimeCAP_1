"""An append-only view of cited news snapshots available at each original training cutoff."""
from value_daylookup import (np,Path,SEED,SEEDS,TASKS,ArgumentParser,read,sha,
      digest,publish,monotonic,table,utc,lru_cache,write_file,info,vi,META,storage,fetch,highest,
      lookup,checkpoint,trace,search_for,PROPOSE,PRESET,schema,programs,FOUNDATION,LATER,EARLY,eligible,
      article,LIMIT_CHARS,TEST,REVISION,SYSTEM,STATIC,ACTS,WHOLE,THEME,CLAUSE,FIXED,HIST,DUAL,DAY)
from value_daychoices import PILOT,arrange,signature_,COLD,PLACEBOS
from value_wikinews import load,READY,BASE,ROOT,DELAY,MAX_LEN
from collections import Counter
from types import SimpleNamespace
import value_daylookup,value_wikinews,value_bench,value_daychoices

# Use only revisions already collected by that clock. No backfilling from any subsequently chosen revision.
HORIZON=7*DAY
ENCODER='chronicle_bullets'
VECTORS=META/(ENCODER+'.json')
ARCHIVE='pages'
UNION='joint'
ORIGINAL='original'
STUDY=BASE/'matches'
SILO=ROOT/'matches'
HISTORY=(FOUNDATION,LATER)


def cfg():
    return dict(seed=SEED,provider=sha(READY),decoder=sha(Path(value_wikinews.__file__)),
        identity='literal complete body without headline',encoder=vi.EMB.name,revision=1)


@lru_cache(1)
def corpus():
    store=load()
    doc=[a for k in sorted(store)for a in store[k]]
    assert all(a['news_clock']+DELAY==a['ready']<a['cut'] and len(a['body'])<=MAX_LEN<=LIMIT_CHARS
              and a['links'] for a in doc)
    return doc,np.array([d['cut']for d in doc],np.int64)


def words():
    for u in corpus()[0]:yield u['body']


def encode(physical):
    assert physical in (0,1)
    # Physical 0/1 map to CUDA 2/3 here. The shared 3090 gate verifies model and UUID.
    with storage():vi.ingest(ENCODER,words(),physical,cfg())


@lru_cache(1)
def matrix():
    v=fetch(ENCODER,words(),cfg())
    return np.stack([v[vi.signature(u)]for u in words()])


def admitted(doc,seen,cut):
    # Deterministic tie break by latest known snapshot and latest bullet on that page.
    assert len(doc)==len(seen)
    left,right=seen.searchsorted([cut-HORIZON,cut],side='right')
    out={}
    for j in range(int(right)-1,int(left)-1,-1):
        u=doc[j]
        assert u['ready']<u['cut']==int(seen[j])<=cut
        if u['ready']<=cut-HORIZON:continue
        out.setdefault(u['key'],j)
    return np.array(list(out.values()),int)


def return_(i):
    assert i>=0
    d=corpus()[0][int(i)]
    return dict(ts=d['ready'],issuer='Wikipedia contributors, Current events',headline=d['subject'],
                excerpt=d['body'])


def actions(s):
    assert s in HISTORY
    return STATIC+ACTS+(()if s==FOUNDATION else (COLD,*PLACEBOS))


def suppliers(s):
    assert s in HISTORY
    base=(PRESET,schema,programs)
    return base,((PROPOSE,schema,programs)if s==FOUNDATION else (PILOT,signature_,arrange))


@lru_cache(2)
def queries(s):
    m={}
    for lab,f,g in suppliers(s):
        x=lookup(lab,s,f,g)[1];m.update(x)
    return m


def previous(t,s):
    a=[trace(lab,t,s,f)for lab,f,g in suppliers(s)]
    np.testing.assert_equal(a[0]['ids'],a[1]['ids'])
    np.testing.assert_equal(a[0]['times'],a[1]['times'])
    order=np.concatenate([q['actions']for q in a]).tolist()
    assert len(order)==len(set(order))
    cols=[order.index(x)for x in actions(s)]
    u={k:np.concatenate([q[k]for q in a],axis=1)[:,cols]for k in
       ('match','stamp','strength','requests','words','scans')}
    return dict(ids=a[0]['ids'],times=a[0]['times'],actions=np.array(actions(s)),**u)


def search(keys,clock,vec,doc,seen,m):
    n=len(clock);out=np.full(keys.shape,-1,np.int32)
    sims=np.zeros(keys.shape,np.float32)
    stamp=np.zeros(keys.shape,np.int64)
    count=np.zeros(keys.shape,np.int32)
    options=np.zeros(n,np.int32)
    for i,cut in enumerate(clock):
        idx=admitted(doc,seen,int(cut))
        options[i]=len(idx)
        js=np.flatnonzero(keys[i]!='')
        if not len(js)or not len(idx):continue
        chosen,sim=highest(m[idx],np.stack([vec[k]for k in keys[i,js]]))
        out[i,js]=idx[chosen];sims[i,js]=sim
        stamp[i,js]=[doc[j]['ready']for j in idx[chosen]]
        count[i,js]=len(idx)
    assert np.array_equal(out>=0,(keys!='')&(options[:,None]>0))
    assert np.all(stamp<clock[:,None])
    return dict(page=out,page_sim=sims,page_at=stamp,page_count=count,available=options)


def replaces(old,score,new,similarity):
    # On a tie the original answer survives. A missing candidate never displaces a real one.
    return (new>=0)&((old<0)|(similarity>score))


def audit(t,s):
    old=previous(t,s);stamps=old['times']
    v=search(old['requests'],stamps,queries(s),*corpus(),matrix())
    assert np.all(old['stamp']<stamps[:,None])
    picked=replaces(old['match'],old['strength'],v['page'],v['page_sim'])
    report=[]
    for j,k in enumerate(actions(s)):
        a=old['match'][:,j]>=0;b=v['page'][:,j]>=0;u=picked[:,j]
        report.append(dict(task=t,period=s,arm=k,cases=len(a),requested=int((old['requests'][:,j]!='').sum()),
            original=int(a.sum()),with_news=int((a|b).sum()),extra=int((~a&b).sum()),displaced=int((a&u).sum()),
            returned_news=int(u.sum()),distinct_news=len(set(v['page'][u,j]))))
    return old|v|dict(replaces=picked),report


def config(s):
    return dict(stage=s,source=cfg(),vectors=sha(VECTORS),method=sha(Path(__file__)),period=HORIZON,
       parents=[sha(search_for(lab,s))for lab,f,g in suppliers(s)],actions=list(actions(s)),
       seeds=list(SEEDS),limit=LIMIT_CHARS,criterion='single top cosine, tie to original',
       code=[sha(Path(m.__file__))for m in (value_daylookup,value_daychoices)])


def mark(s):return STUDY/s/'summary.json'
def paths(t,s):return STUDY/s/(t+'.json'),SILO/s/(t+'.npz')


def index(s):
    start=monotonic();meta=config(s);f=mark(s)
    if not f.exists():
        total=[];files={}
        for t in TASKS:
            g,p=paths(t,s)
            if not g.exists():
                result,lines=audit(t,s)
                write_file(p,result)
                publish(g,dict(config=meta,rows=lines,data=sha(p)))
            v=read(g);assert v['config']==meta and v['data']==sha(p)
            files[t]=sha(g);total.extend(v['rows'])
            print(utc(),s,t,round(monotonic()-start,1),flush=True)
        publish(f,dict(config=meta,files=files,table=table(f.with_suffix('.csv'),total),
             utc=utc(),seconds=monotonic()-start))
    d=read(f)
    assert d['config']==meta and sha(f.with_suffix('.csv'))==d['table']


@lru_cache(14)
def replay(t,s):
    g,p=paths(t,s);d=read(mark(s))
    assert d['config']==config(s)and sha(g)==d['files'][t]and sha(p)==read(g)['data']
    with np.load(p,allow_pickle=False)as h:return dict(h)


def statements(t,s):
    h=replay(t,s);z=info(t,s)
    np.testing.assert_equal(h['ids'],z['ids'])
    np.testing.assert_equal(h['times'],z['times'])
    out=[]
    for i,uid in enumerate(z['ids']):
        # The original readings already exist. Never regenerate an old prompt.
        docs={k:return_(int(h['page'][i,j]))for j,k in enumerate(actions(s))if h['page'][i,j]>=0}
        out.append(dict(id=str(uid),cut=int(z['times'][i]),start=int(z['start'][i]),end=int(z['end'][i]),docs=docs))
    return out


def reading(s,v):
    assert v==TEST
    return dict(archive=sha(mark(s)),program=sha(Path(__file__)),grader=sha(Path(value_bench.__file__)),
       revision=REVISION,system=digest(SYSTEM),seed=SEED,seeds=list(SEEDS),temperature=0.,top_p=1.,
       output=1,limit=LIMIT_CHARS,stage=s)


def score(s):return value_bench.key_(STUDY/'reader',s,TEST)


def judge(s,physical=None):
    args=SimpleNamespace(physical=physical,inspect=physical is None)
    value_bench.run(args,[s],[TEST],STUDY/'reader',reading,statements)


def run():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('encode','index','inspect','read'))
    parser.add_argument('--stage',choices=HISTORY)
    parser.add_argument('--physical',type=int,choices=[0,1])
    a=parser.parse_args()
    assert (a.physical is not None)==(a.action in ('encode','read'))
    assert (a.stage is not None)==(a.action!='encode')
    if a.action=='encode':encode(a.physical)
    elif a.action=='index':index(a.stage)
    else:judge(a.stage,a.physical)


if __name__=='__main__':run()
