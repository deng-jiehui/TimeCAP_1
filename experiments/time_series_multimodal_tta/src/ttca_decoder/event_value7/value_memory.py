"""Attribute the value of current text separately from predictable historical reader biases."""
from value_data import (OUT,TASKS,SEEDS,read,sha,Path,digest,publish,training,utc,Counter,np,monotonic,
                        ArgumentParser,table,stats,vote)
from value_panel import batch,marker,posterior,PROMPTS,TEXT,TITLE
from value_contrast import logcontrast,condition
from value_check import metrics,effects,brier
from collections import defaultdict

REPORT=OUT/'diagnosis/reference'
# A diagnostic sensitivity grid. Only original training calibration may pick the strength.
GRID=(0.,.125,.25,.5,.75,1.)
TAU=.5


def lookup(z,index,mask=None,mode=TEXT):
    """Reconstruct public history under a specified policy, without consulting unselected reports."""
    n=len(z['times'])
    assert index.shape==(len(SEEDS),n)
    i=index.clip(min=0)
    j=np.arange(n)
    doc=z['doc'][j,i]
    found=(index>=0)&(doc!='')
    if mask is not None:found &= mask
    m=z[mode][j,i]
    h=z[TITLE][j,i]
    signal=logcontrast(m,h)
    signal[~found]=0.
    previous=np.searchsorted(z['times'],z['times'],side='left')
    assert np.all(previous<=np.arange(n)) and np.all(np.diff(previous)>=0)
    zero=np.zeros_like(signal[:,:1])
    totals=np.concatenate((zero,np.cumsum(signal,1)),axis=1)
    counts=np.concatenate((np.zeros_like(found[:,:1],dtype=int),np.cumsum(found,1)),axis=1)
    hist=totals[:,previous]/np.maximum(1,counts[:,previous,None])
    lag=np.where((previous>0)[None,:,None],signal[:,(previous-1).clip(min=0)],0.)
    return found,hist,signal,lag


def revised(z,terms,current,scale=TAU,read_gate=None,past_only=False,substitute=False):
    found,bias,delta,lag=terms
    if substitute:delta=lag
    step=np.broadcast_to(np.asarray(scale,float),found.shape).copy()
    mix=np.broadcast_to(np.asarray(current,float),found.shape)
    assert np.all((mix>=0)&(mix<=1))
    if not past_only:
        step[~found | ~np.any(delta!=0,axis=-1)]=0.
    if read_gate is not None:step[~read_gate]=0.
    value=bias+mix[:,:,None]*(delta-bias)
    q=condition(z['p'],value,step)
    chosen=posterior(z,q)
    assert np.array_equal(z['pred'][step==0],chosen[step==0])
    return q,chosen


def diagnostic(stage):
    assert stage in ('fit','cal')
    t0=monotonic()
    folder=REPORT/stage
    if (folder/'complete.json').exists():
        assert read(folder/'complete.json')['source']==sha(Path(__file__))
        return
    rows=[];byseed=[];grid=defaultdict(list)
    for t in TASKS:
        z=batch(t,stage)
        y=training(t)[z['ix']]
        for j,lab in enumerate(PROMPTS):
            index=np.full_like(z['pred'],j)
            terms=lookup(z,index)
            for level in GRID:
                q,a=revised(z,terms,level,past_only=level==0.)
                score=metrics(z,y,a,q)
                grid[lab,level].append(score['macro_f1'])
                rows.append(dict(task=t,query=lab,fresh=level,**score,
                            **effects(z,y,a,q,np.ones(len(y),bool))))
                for s,v in enumerate(stats(y,a,q)):
                    byseed.append(dict(task=t,query=lab,fresh=level,seed=SEEDS[s],f1=v[0],auc=v[4]))
    for label in PROMPTS:
        print(label,' '.join('%g=%.4f'%(w,100*np.mean(grid[label,w]))for w in GRID))
    refs={k:table(folder/(k+'.csv'),v)for k,v in [('metrics',rows),('seeds',byseed)]}
    publish(folder/'complete.json',dict(inputs=sha(marker(stage)),source=sha(Path(__file__)),
                files=refs,seeds=list(SEEDS),seconds=monotonic()-t0,utc=utc(),grid=list(GRID),tau=TAU))


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=['fit','cal'])
    diagnostic(cli.parse_args().stage)
