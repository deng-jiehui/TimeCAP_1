"""A bounded conditional likelihood for paired descriptions, trained before each deployment."""
from value_foilscan import (ROOT,VAULT,DAY,SEED,SEEDS,TASKS,SPEC,Path,read,sha,utc,digest,publish,table,
       ArgumentParser,monotonic,defaultdict,Counter,OUT,lru_cache,query,storage,vi,signature,section,
       vector_text,DB,META,queries,clean,SOURCES,Vectors,sqlite3,closing,state,previous,catalogue,archive,
       BOOK,CONTRACT,frequency,np,fixed,limit,history,data,vectors,rows,paragraph,trials,CHECK,spec,
       FLEET,GENERIC,PROMPTS,VERSIONS,options,SIDES,load as scan,note as corpus,params,SELECT,SINGLE,SPLIT,AUTO,
       save_npz,current)
from value_assimilate import controls,normal,residual,training,stats,posterior,vote
from value_prospect import brier,moved
from value_skills import BOUND
from value_rehearse import role
from value_revelation import reach
import value_assimilate,value_foilscan

AREA=ROOT/'readout'
RIDGE=8.
EPS=1.e-10
MODES=('contrast','body','headline','positive','signed','mean')
STAGES=('fit','cal','review')


def contrast(a,key):
    x,y,h,g=a.transpose(3,0,1,2)
    if key in ('contrast','signed'):return x-y
    if key=='body':return (x-y)-(h-g)
    if key=='headline':return h-g
    if key=='positive':return x.copy()
    if key=='mean':return (x+y)*.5
    raise KeyError(key)


def corrections(h,z,train,now,focus,mask):
    n=len(train);shape=now.shape
    assert n==len(h['y']) and tuple(shape[1:])==(len(focus),shape[2])
    source=np.where(mask,np.concatenate((train,now)),np.nan).reshape(len(mask),-1)
    scores,valid=normal(source[:n],source[n:])
    # Use the same context as in the earlier rank readers. No live means or covariances.
    innov=residual(h['context'],controls(z),scores,valid)
    ix=np.repeat(focus,shape[2])
    p=h['p'][:,ix];y=h['y'][:,None]==ix
    numerator=(innov[:n]*(y-p)).sum(0)
    denominator=(innov[:n]**2*(p*(1.-p))).sum(0)
    beta=numerator/(denominator+RIDGE)
    a=innov[n:]*beta
    a=a.clip(-BOUND,BOUND)
    assert not np.any(a[~valid[n:]])and np.isfinite(a).all()
    return a.reshape(shape),beta.reshape(shape[1:]),valid[:n].sum(0).reshape(shape[1:])


def fit(h,z,past,live):
    focus=np.array([r['focus']for r in live['layout']])
    mask=np.concatenate((past['idx'],live['idx']))>=0
    shifts=[];params=[];support=[]
    for key in MODES:
        if key=='signed':
            shifts.append(active)
            params.append(signed)
            support.append(old)
            continue
        x=contrast(past['values'],key)
        u=contrast(live['values'],key)
        a,b,n=corrections(h,z,x,u,focus,mask)
        if key=='contrast':active=a;signed=b;old=n
        if key in ('contrast','body','headline','positive'):a=np.where(b>0.,a,0.)
        shifts.append(a);params.append(b);support.append(n)
    return dict(correction=np.stack(shifts),slope=np.stack(params),support=np.stack(support),
           seen=live['idx']>=0,index=live['idx'],ix=z['ix'],ids=z['ids'],focus=focus)


def earlier(t,s,probe):
    h,z=history(t,s);groups=defaultdict(list)
    _,latest=probe(t,s)
    for q in previous(s):
        a,d=probe(t,q)
        ok=a['end']<limit(t,s)
        assert d['layout']==latest['layout']
        for k in ('ids','ix','idx','values'):groups[k].append(d[k][ok])
    past={k:np.concatenate(v)for k,v in groups.items()}
    for k in ('ids','ix'):np.testing.assert_array_equal(past[k],h[k])
    return h,z,past,latest


def compute(t,s):
    h,z,old,d=earlier(t,s,scan)
    info=dict(end=int(max(h['end'])),start=int(min(z['times'])),n=len(h['ix']),
              support=digest(h['ids'].tolist()),layout=d['layout'])
    return info,fit(h,z,old,d)


def stamp(s):return AREA/s/'complete.json'


def cfg(s):
    return dict(program=sha(Path(__file__)),inputs=[sha(corpus(q))for q in (*previous(s),s)],
        version=sha(Path(value_foilscan.__file__)),reader=sha(Path(value_assimilate.__file__)),
        seed=SEED,seeds=list(SEEDS),stage=s,ridge=RIDGE,clip=BOUND,methods=list(MODES))


def build(s):
    tic=monotonic();dest=stamp(s);settings=cfg(s)
    if dest.is_file():
        for t in TASKS:load(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        f=dest.parent/(t+'.npz');m=f.with_suffix('.json')
        if not m.is_file():
            start=monotonic();info,outputs=compute(t,s)
            if f.exists():
                with np.load(f,allow_pickle=False)as prev:
                    for k,v in outputs.items():np.testing.assert_array_equal(prev[k],v)
            else:save_npz(f,**outputs)
            publish(m,dict(cfg=settings,hash=sha(f),detail=info,utc=utc(),seconds=monotonic()-start))
        d=read(m);assert d['cfg']==settings and d['hash']==sha(f)
        files[t]=sha(m)
        print(utc(),s,t,len(d['detail']['layout']),round(monotonic()-tic,2))
    publish(dest,dict(cfg=settings,files=files,utc=utc(),seconds=monotonic()-tic))


@lru_cache(21)
def load(t,s):
    z=state(t,s);f=stamp(s)
    ref=read(f);i=f.parent/(t+'.json');m=read(i);p=i.with_suffix('.npz')
    assert m['cfg']==cfg(s)==ref['cfg']and sha(i)==ref['files'][t]and sha(p)==m['hash']
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    np.testing.assert_array_equal(d['ids'],z['ids'])
    assert m['detail']['end']<min(z['times'])
    return z,d|m['detail']


def vector(z,d,j,rule,method):
    m=MODES.index(method);n=len(z['ix'])
    if isinstance(rule,str):lookup=np.full(n,SELECT.index(rule))
    else:lookup=rule
    i=np.arange(n)
    delta=np.zeros_like(z['p'][0])
    delta[:,d['focus'][j]]=d['correction'][m,i,j,lookup]
    evidence=d['index'][i,j,lookup]
    assert not np.any(delta[evidence<0])
    return evidence,delta


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',nargs='+',choices=STAGES)
    for s in p.parse_args().stage:build(s)
