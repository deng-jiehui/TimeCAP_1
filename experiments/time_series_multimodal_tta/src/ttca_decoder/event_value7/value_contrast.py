"""Estimate the information added by the body beyond its own timestamp, issuer and headline."""
from value_data import (OUT,SETUP,TASKS,SEEDS,read,publish,sha,Path,table,np,Counter,utc,training,
                        monotonic,ArgumentParser,stats,vote)
from value_panel import (marker,batch,modify,posterior,PROMPTS,TEXT,TITLE)
from value_check import brier,metrics,effects
from scipy.special import softmax
from scipy.stats import rankdata
from collections import defaultdict

OUTPUT=OUT/'diagnosis/contrast'
LOG_EPS=1.e-12
TYPES=('straight','raw_title','answered','relative','power','contrast','difference','rank','negative')


def center(u):
    return u-u.mean(axis=-1,keepdims=True)


def logcontrast(m,h):
    """A common multiplicative answer scale cancels, even when neutral mass changes."""
    answer=m[...,:-1]
    control=h[...,:-1]
    diff=center(np.log((answer+LOG_EPS)/(control+LOG_EPS)))
    # Return exact zeros if the normalized directions coincide or are not defined.
    ma=answer.sum(-1,keepdims=True)
    mb=control.sum(-1,keepdims=True)
    same=(ma<=LOG_EPS)|(mb<=LOG_EPS)|(np.max(abs(answer*mb-control*ma),-1,keepdims=True)<=LOG_EPS*ma*mb)
    return np.where(same,0.,diff)


def condition(p,delta,weight=1.):
    """Bayes-like update preserving zero-probability support. No evidence is a bit-exact fallback."""
    w=np.broadcast_to(np.asarray(weight,float),p.shape[:-1])
    logits=np.log(np.where(p>0,p,1.))+w[...,None]*delta
    q=softmax(np.where(p>0,logits,-np.inf),axis=-1)
    keep=(w==0)|np.all(delta==0,axis=-1)
    return np.where(keep[...,None],p,q)


def changes(z,j,method):
    p=z['p'];a=z[TEXT][:,j];b=z[TITLE][:,j]
    delta=logcontrast(a,b)
    if method=='straight':return p
    if method in ('raw_title','answered'):return modify(z,b if method=='raw_title'else a,.25)[0]
    if method=='contrast':x=delta*.5
    elif method=='relative':x=delta*(1.-a[:,[-1]])
    elif method=='power':x=(1.-a[:,[-1]])*center(np.log(a[:,:-1]+LOG_EPS))
    elif method=='difference':x=2*center(a[:,:-1]-b[:,:-1])
    elif method=='rank':
        # A descriptive comparator uses only strictly prior issues and the observation at hand.
        r=a[:,:-1]
        ranks=np.array([np.mean(r[:i+1]<=v,axis=0)for i,v in enumerate(r)])
        x=2*center(ranks)
    elif method=='negative':x=-delta*.5
    else:raise ValueError(method)
    x[z['doc'][:,j]=='']=0.
    return condition(p,x)


def run(stage):
    assert stage in ('fit','cal')
    start=monotonic()
    folder=OUTPUT/stage
    mark=folder/'complete.json'
    if mark.is_file():
        assert read(mark)['base']==sha(marker(stage))
        return
    rows=[];individual=[];transitions=[]
    avg=defaultdict(list)
    summary=defaultdict(list)
    for t in TASKS:
        z=batch(t,stage)
        y=training(t)[z['ix']]
        for j,policy in enumerate(PROMPTS):
            for method in TYPES:
                q=changes(z,j,method)
                a=posterior(z,q)
                per_seed=stats(y,a,q)
                avg[method,policy].append(per_seed[:,0])
                head=dict(task=t,method=method,query=policy)
                for s,seed in enumerate(SEEDS):
                    individual.append(dict(head,seed=seed,macro_f1=per_seed[s,0],auroc=per_seed[s,4]))
                for split in ('all','early','late'):
                    if split=='all':mask=np.ones(len(y),bool)
                    elif split=='early':mask=np.arange(len(y))<len(y)//2
                    else:mask=np.arange(len(y))>=len(y)//2
                    changes_=effects(z,y,a,q,mask)
                    score=metrics(z,y[mask],a[:,mask],q[:,mask])
                    rows.append(dict(head,period=split,**changes_,**score))
                    summary[method,policy,split].append(list(score.values()))
                if method not in ('answered','contrast'):continue
                pre=vote(z['pred'],q.shape[-1])
                post=vote(a,q.shape[-1])
                for k in np.flatnonzero(pre!=post):
                    transitions.append(dict(head,id=str(z['ids'][k]),stream=z['stream'][k,j],
                         before=int(pre[k]),after=int(post[k]),observed=int(y[k]),
                         from_correct=bool(pre[k]==y[k]),to_correct=bool(post[k]==y[k])))
    for m in TYPES:
        for policy in PROMPTS:
            v=np.mean(avg[m,policy],axis=0)
            a=np.mean(summary[m,policy,'all'],0)
            print(m,policy,' '.join('%.3f'%(x*100)for x in (v.mean(),*v,a[4],a[5])))
    files={k:table(folder/(k+'.csv'),v)for k,v in [('metrics',rows),('seeds',individual),('changes',transitions)]}
    publish(mark,dict(base=sha(marker(stage)),source=sha(Path(__file__)),methods=list(TYPES),files=files,
            stage=stage,seconds=monotonic()-start,seeds=list(SEEDS),utc=utc(),exploratory=True))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['fit','cal'])
    run(parser.parse_args().stage)
