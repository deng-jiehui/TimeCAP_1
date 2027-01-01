"""Can a time-causal transfer of rank explain differences in the all-feed information probe?

Diagnostics use *already frozen* offline multi-feed predictions and confer no free lookups.
Each sample is ranked against the preceding and current probability vectors only.
"""
from value_swap import (OUT,ROOT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,informative,legacy,moved,reach,BOUND,
       absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,STATION,ARTICLE,VIEW,MIN,
       periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,re,EXPLORE,ALL,FORMS,
       TYPES,DEPLOY,CLIP,RIDGE,EPS,posterior_,fast,prior_value,quality,tickets,columns,base,marker as costed,
       load,mixed,pre,response_,additional,CALENDAR)
import value_swap

from value_probes import forecasts,columns as include,name as probe,metrics,brier
from value_exposures import AREA,MARK as EXPOSE,load as reports
import value_exposures,value_probes
from scipy.special import expit,logit,softmax,ndtri
from scipy.stats import rankdata
from hashlib import sha256

HOME=ROOT/'routes'
HORIZON=63
COLD=12
KINDS=('regular','issued','short','all_issued','source_only','observed','forecasts')
WEIGHT=.5
PHASES=('fit','cal')


def quantile(before,now,proposal,span=HORIZON,minimum=COLD):
    # 'before' and 'proposal' can comprise one or many seeds. Never peek at tomorrow's distribution.
    assert before.shape==proposal.shape==now.shape
    s,n,k=before.shape
    a=now.copy()
    for i in range(minimum-1,n):
        q=proposal[:,max(0,i-span+1):i+1,:]
        src=before[:,max(0,i-span+1):i+1,:]
        u=q[:,[-1]]
        j=(q<u).sum(1);b=(q<=u).sum(1)-1
        x=np.sort(src,axis=1)
        def get(pos):return np.take_along_axis(x,pos[:,None,:],1)[:,0]
        a[:,i]=.5*(get(j)+get(b))
    denom=a.sum(-1,keepdims=True)
    return np.divide(a,denom,out=now.copy(),where=denom>EPS)


def fresh(t,s):
    z,readings=forecasts(t,s)
    base_=z['p']
    out={'fixed':base_}
    assert np.all(np.diff(z['times'])>0)
    assert np.isfinite(base_).all()
    for name in KINDS:
        u=readings[name];q=quantile(base_,base_,u)
        out['rank_'+name]=q
        out['half_'+name]=base_+WEIGHT*(q-base_)
        if name=='regular':continue
        r=out['rank_regular']
        v=base_+WEIGHT*(q-r)
        v=v.clip(0.,1.)
        out['residual_'+name]=v/v.sum(2,keepdims=True)
    return z,out


def analyze(s):
    dest=HOME/(s+'.json');tic=monotonic()
    cfg=dict(reader=sha(probe(s)),preflight=sha(value_swap.STAMP),seed=SEED,seeds=list(SEEDS),span=HORIZON,
             minimum=COLD,kinds=list(KINDS),weight=WEIGHT,code=sha(Path(__file__)))
    if dest.exists():
        d=read(dest);assert d['cfg']==cfg and d['rows']==sha(dest.with_suffix('.csv'))
        return
    assert not (OUT/'frozen.json').exists()
    rows=[];summary=defaultdict(list)
    for t in TASKS:
        z,results=fresh(t,s)
        for name,q in results.items():
            if t not in informative():q=z['p']
            y=training(t)[z['ix']]
            a=posterior(z,q)
            report=metrics(z,y,a,q)
            rows.append(dict(task=t,stage=s,method=name,n=len(y),**report))
            summary[name].append([report[k]for k in ('macro_f1','auroc','brier')])
    for m,d in summary.items():
        print(s,m,*np.round(np.mean(d,axis=0)*100,3),np.round(np.array(d)[:5,0]*100,2))
    publish(dest,dict(cfg=cfg,rows=table(dest.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',nargs='+',choices=PHASES)
    for s in p.parse_args().stages:analyze(s)
