"""Check for directional bias with older, already available readings. No future permutations."""
from value_data import (OUT,TASKS,SEEDS,DAY,SEED,np,read,sha,publish,Path,table,training,ArgumentParser,
                        monotonic,utc,stats,vote)
from value_panel import (batch,marker,posterior,PROMPTS,TEXT,TITLE)
from value_contrast import condition,logcontrast
from value_check import metrics,effects
from collections import defaultdict
from scipy.special import softmax

DEST=OUT/'diagnosis/timing'
MODES=('fixed','current','lag1','lag8','lag16','old_mean','same_rank','static')


def past_ix(z):
    # Search a common previous forecast time, even when a clock is repeated.
    ts=z['times']
    assert np.all(np.diff(ts)>=0)
    j=np.searchsorted(ts,ts,side='left')-1
    assert np.all(ts[j[j>=0]]<ts[j>=0])
    return j


def alternatives(z,arm):
    r=logcontrast(z[TEXT][:,arm],z[TITLE][:,arm])
    j=past_ix(z)
    yield 'fixed',np.zeros_like(r)
    yield 'current',r
    for lag in (1,8,16):
        wanted=j-lag+1
        yield 'lag'+str(lag),np.where((wanted>=0)[:,None],r[wanted.clip(min=0)],0.)
    past=np.concatenate([np.zeros_like(r[:1]),np.cumsum(r,0)])
    stop=j+1
    yield 'old_mean',past[stop]/np.maximum(stop[:,None],1)
    # Descriptive past forecast-matched controls, no outcome or current article used.
    p=z['p'].mean(0)
    nearby=np.zeros_like(r)
    for k in np.flatnonzero(stop>0):
        ix=np.argsort(np.sum((p[:stop[k]]-p[k])**2,-1),kind='stable')
        nearby[k]=np.mean(r[ix[:8]],axis=0)
    yield 'same_rank',nearby
    yield 'static',np.where(np.arange(len(r))[:,None]>15,r[:16].mean(0),0.)


def run(stage):
    assert stage in ('fit','cal')
    start=monotonic()
    folder=DEST/stage
    if (folder/'complete.json').exists():return
    result=[]
    average=defaultdict(list)
    for t in TASKS:
        z=batch(t,stage)
        y=training(t)[z['ix']]
        for j,label in enumerate(PROMPTS):
            for name,delta in alternatives(z,j):
                if name=='static' and z['times'][15]>=z['times'][16]:
                    delta[z['times']<=z['times'][15]]=0.
                p=condition(z['p'],delta,.5)
                a=posterior(z,p)
                score=metrics(z,y,a,p)
                audit=effects(z,y,a,p,np.ones(len(y),bool))
                result.append(dict(task=t,query=label,anchor=name,**score,**audit))
                average[label,name].append(score['macro_f1'])
    for label in PROMPTS:
        print(stage,label,' '.join('%s=%.3f'%(key,np.mean(average[label,key])*100)for key in MODES))
    publish(folder/'complete.json',dict(inputs=sha(marker(stage)),code=sha(Path(__file__)),seeds=list(SEEDS),
             result=table(folder/'timing.csv',result),utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=['fit','cal'])
    run(p.parse_args().stage)
