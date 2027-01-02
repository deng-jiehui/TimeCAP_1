"""Test geographic and market transfer of a named observation, strictly before calibration."""
from value_relationcheck import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,Counter,base,FOLDER,LIBRARY,CATALOG,RECEIPT,fit,
    eligible,prior,combine,indices,subset_,pay,MAXIMUM,ENOUGH,TOL,incidence,values,source,CLOSE,TRAIN,
    RIDGE,MIN,select,inputs,innovations,ROOT,RAWDATA,steps,check,CERT)
from value_replyloss import SPEC,batches
from value_assimilate import fit_step
from value_queryscope import menu
from scipy.stats import spearmanr
import value_relationcheck,value_queryscope,value_assimilate,value_replyloss

LOCATION=ROOT/'transfer'
PROOF=LOCATION/'evidence.json'
PROFILES=RAWDATA/'transfer'
LOCAL='own'
OTHER='elsewhere'
POOL='pooled'
AGREE='intersection'
REVERSE='disputed'
PROTECT='veto'
METHODS=(LOCAL,OTHER,POOL,AGREE,REVERSE,PROTECT)
MATCH=('all_leads','same_lead')


def homologous(own,other):
    def signature(v):return v['category'],v['metric']
    names={signature(v):j for j,v in enumerate(other)}
    assert len(names)==len(other)
    return np.array([names.get(signature(r),-1)for r in own],int)


def neighbors(t):
    return [s for s in TASKS if s in eligible()and t!=s and SPEC[s]['classes']==SPEC[t]['classes']]


@lru_cache(7)
def panel(t):
    z=combine(t)
    m,u,v=inputs(t,z)
    assert np.all(v['latest']<z['times'][:,None])
    return z,m,u


def mature(z,cut,lead=None):
    ok=z['end']<cut
    if lead is not None:ok&=(z['start']-z['times']==lead)
    return np.flatnonzero(ok)


def estimate(p,y,x,seen):
    n=seen.sum(0);beta=fit_step(p,x,y)
    beta[n<MIN]=0.
    mean=x.T@(np.eye(p.shape[1])[y]-p)
    noise=(x*x).T@(p*(1.-p))
    score=mean/np.sqrt(1.+noise)
    score[n<MIN]=np.nan
    return dict(n=n,score=score,beta=beta)


def own(t,h,query=None):
    z,m,u=panel(t)
    history=select(z,h)
    if query is not None:q,new=query
    else:q,new=select(z,np.array([],int)),u[:0]
    assert query is None or history['end'].max()<q['times'].min()
    p=history['p'].mean(0);b=q['p'].mean(0)
    x,ok=source.innovation(p,u[h],b,new,incidence(m,u.shape[1]).astype(float))
    n=len(p)
    out=estimate(p,history['y'],x[:n],ok[:n]>0)
    return out|dict(x=x[n:],seen=ok[n:]>0,through=int(history['end'].max()))


@lru_cache(120)
def saved(s,cut,lead):
    z,m,u=panel(s)
    h=mature(z,cut,lead)
    if len(h)<MIN or menu(s)['through']>=cut:return None
    out=own(s,h)
    assert out['through']<cut
    return out


def external(t,cut,lead=None):
    z,m,u=panel(t)
    k=z['p'].shape[-1]
    num=np.zeros((len(m),k))
    score=num.copy();support=np.zeros(len(m),int)
    last=0
    for s in neighbors(t):
        out=saved(s,cut,lead)
        if out is None:continue
        j=homologous(m,panel(s)[1])
        valid=(j>=0)&(out['n'][j]>=MIN)
        ix=j[valid]
        num[valid]+=out['beta'][ix]
        score[valid]+=out['score'][ix]
        support+=valid
        last=max(last,out['through'])
    denom=np.maximum(support[:,None],1)
    return dict(beta=num/denom,score=np.where(support[:,None]>0,score/denom,np.nan),
                support=support,through=last)


def decisions(a,b,n):
    """All classes share a single coefficient per source. Compare directions after centering."""
    dot=(a*b).sum(-1,keepdims=True)
    positive=(dot>0)&(n[:,None]>0)
    disputed=(dot<0)&(n[:,None]>0)
    pooled=np.where(n[:,None]>0,.5*(a+b),a)
    return {LOCAL:a,OTHER:b,POOL:pooled,REVERSE:a*disputed,AGREE:pooled*positive,
            PROTECT:a*(~disputed)}


def delta(x,beta):
    d=x[:,:,None]*beta
    return d/np.maximum(1.,np.max(np.abs(d),axis=-1,keepdims=True)/MAXIMUM)


def forecast(t,d,q,x,cut,lead):
    h=mature(d,cut,lead)
    if len(h)<MIN:return None
    actual=own(t,h,(q,x))
    alt=external(t,cut,lead)
    assert max(actual['through'],alt['through'],menu(t)['through'])<cut
    coef=decisions(actual['beta'],alt['beta'],alt['support'])
    return dict(x=actual['x'],seen=actual['seen'],coef=coef,other=alt,
         latest=max(actual['through'],alt['through']),n=actual['n'])


INITIAL='9bfbc60d6b5b2434bac0c1ccf96fd03846d1b4ebe35d24402bc4e8337f4e5aa6'


def active_dates(z):
    later=np.flatnonzero(z['phase']==1)
    for v in value_replyloss.cuts(select(z,later)):
        yield later[v]


def verify_prior(t,meta,cfg):
    if meta['cfg']==cfg:return
    assert meta['cfg']==dict(cfg,code=INITIAL)
    z=combine(t)
    previous=[idx for _,idx in batches(z)if z['phase'][idx[0]]==1]
    current=list(active_dates(z))
    assert len(current)==len(previous)
    for a,b in zip(current,previous):np.testing.assert_equal(a,b)


def diagnostics(t,lead):
    z,m,u=panel(t);adj=neighbors(t)
    j=[];records=[]
    for idx in active_dates(z):
        assert z['phase'][idx].min()==1
        cutoff=int(z['times'][idx].min())
        periods=z['start'][idx]-z['times'][idx]
        for gap in np.unique(periods)if lead else [None]:
            i=idx if gap is None else idx[periods==gap]
            q=select(z,i)
            r=forecast(t,z,q,u[i],cutoff,gap)
            shape=len(i),len(m);v={}
            if r is None:
                for k in METHODS:
                    for field in ('brier','net','active'):v[k+'_'+field]=np.zeros(shape)
                v.update(index=i,through=np.zeros(len(i),int),available=np.zeros(shape,bool))
            else:
                v.update(index=i,through=np.full(len(i),r['latest']),available=r['seen'])
                for k,w in r['coef'].items():
                    a=pay(q,delta(r['x'],w))
                    for field in ('brier','net','active'):v[k+'_'+field]=a[field]
            records.append(v);j.extend(i)
    order=np.argsort(j)
    out={k:np.concatenate([a[k]for a in records])[order]for k in records[0]}
    np.testing.assert_equal(out['index'],np.flatnonzero(z['phase']==1))
    assert np.all(out['through']<z['times'][out['index']])
    return out


def agreement(x,y):
    valid=np.isfinite(x*y)
    a=x[valid];b=y[valid]
    pos=int((a*b>0).sum())
    rev=int((a*b<0).sum())
    correlation=float(spearmanr(a,b)[0])if len(a)>2 and np.ptp(a)>0 and np.ptp(b)>0 else None
    return dict(pos=pos,neg=rev,ties=len(a)-pos-rev,observed=len(a),rho=correlation)


def chronology(t):
    z,m,_=panel(t)
    (i,j),(h,k)=steps(z)
    a,b,c=[own(t,ix)['score']for ix in (i,j,k)]
    past=a+b
    peer=external(t,int(z['times'][k[0]]))['score']
    for family in ('all',*sorted({v['category']for v in m})):
        mask=np.array([family in ('all',v['category'])for v in m])
        for name,x in [('own_early',past),('others_early',peer)]:
            yield dict(task=t,family=family,source=name,**agreement(x[mask],c[mask]))


def summary(t,match,d):
    # All measurements evaluated, divided by the number of eligible measurements within this task.
    # Negative outcomes for a policy are not removed. No optimum after the fact.
    n,r=d['available'].shape
    for name in METHODS:
        a,b,c=[d[name+'_'+s]for s in ('brier','net','active')]
        assert np.all((c==0)|(c==1))and not np.any(c[~d['available']])
        yield dict(task=t,match=match,method=name,n=n,measurements=r,seen=int(d['available'].sum()),
             considered=n*r,active=int(c.sum()),gain=float(a.sum()/r),net=float(b.sum()/r),
             help=float(np.maximum(0.,b).sum()/r),harm=float(np.maximum(0.,-b).sum()/r),
             beneficial=int((a.sum(0)>0.).sum()))


def spec():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),cap=MAXIMUM,reference=sha(CERT),
            compare=list(METHODS),eligibility='same ordered labels, category and measurement. Strictly prior.',
            minimum=MIN,regularization=RIDGE,features=list(MATCH),
            parent=[sha(Path(v.__file__))for v in (value_queryscope,value_relationcheck,
                                       value_assimilate,value_replyloss)])


def run():
    tic=monotonic();check();cfg=spec();f=PROOF
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        files={};a=[];b=[]
        for t in TASKS:
            if t not in eligible():continue
            path=LOCATION/(t+'.json')
            dest=PROFILES/(t+'.npz')
            if not path.exists():
                history=list(chronology(t));stats=[];audit={}
                for index,k in enumerate(MATCH):
                    d=diagnostics(t,index)
                    stats+=list(summary(t,k,d))
                    audit.update({k+'_'+key:v for key,v in d.items()})
                write_file(dest,audit)
                publish(path,dict(cfg=cfg,history=history,stats=stats,data=sha(dest)))
            m=read(path);verify_prior(t,m,cfg);assert m['data']==sha(dest)
            with np.load(dest,allow_pickle=False)as u:
                z=combine(t)
                for phase in MATCH:
                    j=u[phase+'_index']
                    np.testing.assert_equal(j,np.flatnonzero(z['phase']==1))
                    assert np.all(u[phase+'_through']<z['times'][j])
            files[t]=sha(path);a+=m['history'];b+=m['stats']
            print(utc(),t,len(a),len(b),flush=True)
        publish(f,dict(cfg=cfg,signs=table(LOCATION/'signs.csv',a),stats=table(LOCATION/'stats.csv',b),
             files=files,utc=utc(),seconds=monotonic()-tic))
    a=read(f);assert a['cfg']==cfg
    for t,v in a['files'].items():assert sha(LOCATION/(t+'.json'))==v
    for k in ('signs','stats'):assert sha(LOCATION/(k+'.csv'))==a[k]
    return a


if __name__=='__main__':ArgumentParser(description=__doc__).parse_args();print(utc(),run()['seconds'])
