"""Compute the potential change from each single report. Look at settled credit only in a later period."""
from value_waves import (ROOT,MARK,MIN,NTREES,MODELS,SEED,SEEDS,TASKS,STAGES,DAY,AREA,Path,OUT,
      read,utc,publish,save_npz,table,sha,digest,np,lru_cache,ArgumentParser,monotonic,history,limit,
      controls,state,training,posterior,sheets,select,data,WORDS,frequency,CONTRACT,defaultdict,Counter,
      SPEC,stats,vote,mark as parent,load,EPS)
from value_prospect import eligible,role,previous,moved
from value_rehearse import current
from value_check import metrics,brier
from value_skills import logits,BOUND,softmax
from value_revelation import reach
import value_waves,value_prospect,value_skills,value_revelation

HOME=ROOT/'gains'
READS=('report','average','rms','peak')
SHAPES=('all','rare','side')
LEVELS=(.5,1.)
MAIN=('rms','all',1.)
PANEL=STAGES[1:]


def bound(delta):
    centered=delta-delta.mean(-1,keepdims=True)
    return centered*np.minimum(1.,BOUND/np.ptp(delta,axis=-1,keepdims=True).clip(EPS))


def pool(d,method):
    # A probability of the sub-event, compared with its own prior at the same granularity.
    r=d[MODELS[0]if method=='report'else MODELS[1]]
    x=r['prob']
    if method in ('report','average'):q=x.mean(2)
    elif method=='rms':q=np.sqrt(np.mean(x*x,2))
    elif method=='peak':q=x.max(2)
    else:raise KeyError(method)
    return q/q.sum(-1,keepdims=True),r['pi'],r['ok']


def partial(p,pi,mode):
    if mode=='all':return logits(p)-logits(pi)
    common=int(np.argmax(pi))
    x=np.ones_like(p)
    x[...,common]=p[...,common]
    other=(1.-p[...,common])/(1.-pi[common])
    cond=np.where(np.arange(len(pi))==common,x[...,common,None]/pi[common],other[...,None])
    if mode=='rare':return logits(cond)
    if mode=='side':return logits(p)-logits(pi)-logits(cond)
    raise KeyError(mode)


def answer(d,method,mode,gamma):
    p,pi,ok=pool(d,method)
    change=bound(partial(p,pi,mode)*gamma)
    return np.where(ok[None,:,None],change,0.)


def settle(z,sub,y,delta,observed):
    p=z['p'][:,sub];a=z['pred'][:,sub]
    change=delta[:,sub]
    possible=reach(z)[sub]
    change=np.where(possible[None,:,None],change,0.)
    adj=moved(p,change)
    result=(z['off'][:,sub]+z['slope'][:,sub]*adj).argmax(-1)
    base=stats(y,a,p);now=stats(y,result,adj)
    diff=now-base;k=p.shape[-1]
    correct=vote(a,k)==y;better=vote(result,k)==y
    gain=(brier(p,y)-brier(adj,y)).mean(0)
    active=np.any(np.ptp(change,axis=-1)>EPS,axis=0)
    side=role(z,delta.mean(0))[sub]
    info=dict(n=len(y),present=int(observed[sub].sum()),reachable=int(possible.sum()),active=int(active.sum()),
       gain=float(gain.sum()),f=float(diff[:,0].mean()),acc=float(diff[:,3].mean()),auc=float(diff[:,4].mean()),
       flips=int((vote(a,k)!=vote(result,k)).sum()),fix=int((~correct&better).sum()),
       harm=int((correct&~better).sum()),risk=float(gain@gain),f0=float(base[:,0].mean()),
       f1=float(now[:,0].mean()),sigma=float(np.std(now[:,0],ddof=1)),agree=int((diff[:,0]>0).sum()))
    for key,mask in [('defend',side>0),('contest',side<0)]:
        ok=mask&active
        info[key+'_n']=int(ok.sum())
        info[key+'_g']=float(gain[ok].sum())
    return info


def plans(d,k):
    for method in READS:
        if method!='report'and d['units']==1:continue
        for shape in SHAPES:
            if shape!='all'and k<3:continue
            for gamma in LEVELS:
                yield method,shape,gamma


def grade(t,s,cut):
    z,items=load(t,s)
    good=z['end']<cut
    assert np.any(good)and max(z['end'][good])<cut
    y=training(t)[z['ix'][good]]
    for j,d in enumerate(items):
        for method,shape,gamma in plans(d,z['p'].shape[-1]):
            v=answer(d,method,shape,gamma)
            out=settle(z,good,y,v,d['observed'])
            yield dict(task=t,period=s,eligible=t in eligible(),j=j,group=d['key'][0],issuer=d['key'][1],
                       units=d['units'],method=method,shape=shape,gamma=gamma,**out)


def file(s):return HOME/(s+'.json')


def cfg(s):
    return dict(code=sha(Path(__file__)),old=sha(parent(s)),stage=s,
       parents=[sha(Path(m.__file__))for m in (value_waves,value_prospect,value_skills,value_revelation)],
       seed=SEED,seeds=list(SEEDS),cap=BOUND,read=list(READS),levels=list(LEVELS),shapes=list(SHAPES))


def audit(s):
    # No exposing outcomes of the final block. Only report completed fit / calibration records.
    assert s in STAGES[:-1]
    f=file(s);m=STAGES[STAGES.index(s)+1];tic=monotonic()
    if f.exists():
        assert read(f)['params']==cfg(s)and read(f)['hash']==sha(f.with_suffix('.csv'))
        return
    assert not (OUT/'frozen.json').exists()
    rows=[]
    for t in TASKS:
        v=list(grade(t,s,limit(t,m)))
        rows+=v
        print(utc(),s,t,len(v),v[0]['n'],v[0]['eligible'],round(monotonic()-tic,2))
    publish(f,dict(params=cfg(s),hash=table(f.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=STAGES[:-1],nargs='+')
    for s in p.parse_args().stage:audit(s)
