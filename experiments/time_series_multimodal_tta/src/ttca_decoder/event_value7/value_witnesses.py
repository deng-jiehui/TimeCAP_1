"""What was unknown before the search? Estimate price-free, as-of conditional evidence functions.

The same statistic is used for every measurement, word and task. The two fitted periods also
support a check that a query predicts the same kind of forecast error on later arrivals.
"""
from value_swap import (OUT,ROOT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,informative,legacy,moved,reach,BOUND,
       absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,STATION,ARTICLE,VIEW,MIN,
       periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,re,EXPLORE,ALL,FORMS,
       TYPES,DEPLOY,CLIP,RIDGE,EPS,posterior_,fast,prior_value,quality,tickets,columns,base,marker as costed,
       load,mixed,pre,response_,additional,CALENDAR)
import value_swap
from value_atlas import (HOUSE,BOOK,POWER,LANG,DEPTH,HARMONIC,ISSUE,PRESS,bank,STAMP,softmax,rankdata,ndtri,
               sha256,expit,logit,brier,metrics)
import value_atlas
from value_assimilate import normal,residual as orthogonal
import value_assimilate

OPTIONS=HOUSE/'statistics'
FIRST='early'
REG=8.
SMALL=1.e-6
GAP=1.
SHARE=.5


def project(x,control,c,rows):
    values,ok=normal(x[rows],x)
    n=len(rows)
    r=orthogonal(c,control,values,ok)[n:]
    assert np.isfinite(r).all()and not np.any(r[~ok[n:]])
    return r,ok[n:]


def class_covariance(p):
    return np.eye(p.shape[1])*p[:,None,:]-p[:,None,:]*p[:,:,None]


def estimate(x,y,p):
    assert len(x)==len(y)==len(p)and np.all(np.isfinite(x))
    k=p.shape[-1];e=np.eye(k)[y]-p
    v=class_covariance(p)
    m=x.T@e;cov=((x*x).T@v.reshape(len(y),-1)).reshape(-1,k,k)
    b=np.linalg.solve(cov+REG*np.eye(k),m[...,None])[...,0]
    s=m/np.sqrt(cov.diagonal(axis1=-2,axis2=-1)+GAP)
    return m,cov,b,s


def pairwise(m,cov):
    d=cov.diagonal(axis1=-2,axis2=-1)
    den=np.sqrt(GAP+d[:,:,None]+d[:,None,:]-2.*cov)
    return (m[:,:,None]-m[:,None,:])/den


def context(t,h,z,at):
    source=data(t)
    old=previous_indices(h,z)
    assert np.all(source['times'][old]<z['times'])
    # The previous issue is interpreted in the *same* live forecast state as the fresh issue.
    ordered=np.concatenate([h['ix'],z['ix'],old])
    c=np.vstack([h['context'],controls(z),controls(z)])
    x,obs=project(at[ordered],c,h['context'],np.arange(len(h['ix'])))
    return x,obs,old


def contrast(x,obs,y,p):
    m,cov,b,s=estimate(x,y,p)
    ahead=pairwise(m,cov)
    return dict(score=s,vs=ahead,beta=b,total=obs.sum(0),gradient=m,information=cov)


def trends(t,ix):
    u=data(t)
    cuts=tuple(limit(t,q)for q in DEPTH)
    return np.searchsorted(cuts,u['end'][ix],side='right')


def prepare(t,s):
    h,z=history(t,s)
    n=len(h['ix']);m=len(z['ix'])
    rows,pack=bank(t)
    x,ok,old=context(t,h,z,pack['x'])
    stage=trends(t,h['ix'])
    assert stage.max()==DEPTH.index(s)
    assert np.all(np.diff(stage)>=0)
    y=h['y'];p=h['p']
    assert np.all(h['end']<limit(t,s))
    counts=len(set(stage))
    parts=[]
    for i in range(counts):
        test=stage==i
        parts.append(contrast(x[:n][test],ok[:n][test],y[test],p[test]))
    raw=contrast(x[:n],ok[:n],y,p)
    result=dict(ids=z['ids'],ix=z['ix'],old=old,origin=h['ix'],phase=stage,
          fit=x[:n],visible=ok[:n],now=x[n:n+m],seen=ok[n:n+m],past=x[n+m:],was=ok[n+m:],**raw)
    for k in raw:result['by_'+k]=np.stack([d[k]for d in parts])
    return result


def mark(s):return OPTIONS/s/'complete.json'


def settings(s):
    return dict(code=sha(Path(__file__)),source=sha(BOOK),controls=sha(STAMP),step=s,
         seed=SEED,seeds=list(SEEDS),regularization=REG,gap=GAP,
         training={t:int(limit(t,s))for t in TASKS},present=sorted(informative()),
         helpers=[sha(Path(q.__file__))for q in (value_swap,value_atlas,value_assimilate)])


def build(s):
    clock=monotonic();f=mark(s);cfg=settings(s)
    if f.exists():
        for t in TASKS:witnesses(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        doc=f.parent/(t+'.json');p=doc.with_suffix('.npz')
        if not doc.exists():
            tic=monotonic();d=prepare(t,s)
            if not p.exists():save_npz(p,**d)
            else:
                with np.load(p,allow_pickle=False)as src:
                    for k,v in d.items():np.testing.assert_equal(src[k],v)
            publish(doc,dict(cfg=cfg,outputs=sha(p),seconds=monotonic()-tic,utc=utc()))
        entry=read(doc);assert entry['cfg']==cfg and sha(p)==entry['outputs']
        files[t]=sha(doc)
        print(s,t,round(monotonic()-clock,1))
    publish(f,dict(cfg=cfg,files=files,seconds=monotonic()-clock,utc=utc()))


@lru_cache(21)
def witnesses(t,s):
    f=mark(s);h=read(f);doc=f.parent/(t+'.json');p=doc.with_suffix('.npz');r=read(doc)
    assert h['cfg']==r['cfg']==settings(s)and r['outputs']==sha(p)and sha(doc)==h['files'][t]
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    np.testing.assert_array_equal(d['ids'],state(t,s)['ids'])
    return d


def shared(x):
    """A query replicates only when its residual association keeps the sign across periods."""
    return np.maximum(0.,np.min(x,axis=0))-np.maximum(0.,np.min(-x,axis=0))


@lru_cache(7)
def entries(t):
    rows,pack=bank(t)
    names=[]
    for j,d in enumerate(rows):
        for k,(a,b)in enumerate(zip(d['terms'],d['display'],strict=True)):
            assert pack['group'][len(names)]==j
            names.append(dict(j=j,i=k,field=a,word=b,issuer=d['issuer'],title=d['title'],axis=d['axis'],
                              topic=d['topic'],cost=d['expense'],origin=d['origin']))
    return names


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',choices=DEPTH,nargs='+')
    for s in p.parse_args().stages:build(s)
