"""Symmetric effects of material and reader assignment for the frozen matched cross-over."""
from value_data import (OUT,TASKS,SEEDS,SEED,sha,Path,read,publish,table,monotonic,utc,np,ArgumentParser,
    training,matrices)
from value_trials import result,pick,mark as snapshot
from value_switchreader import TRIAL,CLOSE,HOME
from value_separation import CLOCK,REPS,BLOCKS,time_blocks,evaluator
import value_separation,value_switchreader

ORDER=('aa_aa','aa_mm','mm_aa','mm_mm')
EARLY=('one_aa','one_am','one_ma','one_mm')
SCOPES=('paired','first','paired_zero','first_zero')
COMPONENTS=('material','reader','interaction','total','with_auto_reader','with_agent_reader')


def effect(s):
    aa,am,ma,mm=np.moveaxis(s,-1,0)
    query=.5*((aa-ma)+(am-mm))
    reader=.5*((aa-am)+(ma-mm))
    np.testing.assert_allclose(query+reader,aa-mm,atol=1.e-12)
    return np.stack([query,reader,aa-am-ma+mm,aa-mm,am-mm,aa-ma],axis=-1)


def grids():
    def zero(arms):return tuple(a+'_zero'if i in (1,2)else a for i,a in enumerate(arms))
    return ORDER,EARLY,zero(ORDER),zero(EARLY)


def collect(method,t):
    d=result(TRIAL[method],t,CLOSE)
    x=np.array([[pick(d,k)['pred']for k in group]for group in grids()])
    return dict(y=training(t)[d['ix']],n=pick(d,ORDER[0])['p'].shape[-1],pred=x,dates=d['dates'].tolist())


def estimate(d,w):
    p=d['pred'];m,n,s,k=p.shape
    u,i=np.unique(p.reshape(-1,k),axis=0,return_inverse=True)
    scores=matrices(d['y'],u,d['n'],w)[:,:,0]
    return effect(scores[:,i.reshape(-1)].reshape(len(w),m,n,s).mean(-1))


def summaries(x,task,block):
    for j,k in enumerate(SCOPES):
        for a,v in enumerate(COMPONENTS):
            estimates=x[:,j,a]
            lo,hi,_=evaluator.bounds(estimates)
            l,r,_=evaluator.bounds(estimates,len(SCOPES)*len(COMPONENTS))
            yield dict(task=task,scope=k,component=v,block=block,f1=float(estimates[0]),
                lo=lo,hi=hi,adjusted_lo=l,adjusted_hi=r)


def run(method):
    tic=monotonic();p=HOME/method/CLOSE/'effects.json'
    spec=dict(method=method,code=sha(Path(__file__)),script=sha(Path(value_switchreader.__file__)),
        software=sha(Path(value_separation.__file__)),artifact=sha(snapshot(TRIAL[method],CLOSE)),
        seed=SEED,seeds=list(SEEDS),reps=REPS,blocks=list(BLOCKS),groups=[list(g)for g in grids()])
    if p.exists():
        assert read(p)['config']==spec and read(p)['scores']==sha(p.with_suffix('.csv'))
        return
    data={t:collect(method,t)for t in TASKS}
    rows=[]
    for block in BLOCKS:
        w=time_blocks({t:d['dates']for t,d in data.items()},CLOCK,block,REPS)
        total=0.
        for t,d in data.items():
            score=estimate(d,w[t])
            rows.extend(summaries(score,t,block));total+=score
        total/=len(TASKS)
        rows.extend(summaries(total,'equal7',block))
        if block==BLOCKS[0]:
            for j,label in enumerate(SCOPES):
                print(label,*np.round(total[0,j]*100,4),flush=True)
    publish(p,dict(config=spec,scores=table(p.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('method',choices=list(TRIAL))
    run(p.parse_args().method)
