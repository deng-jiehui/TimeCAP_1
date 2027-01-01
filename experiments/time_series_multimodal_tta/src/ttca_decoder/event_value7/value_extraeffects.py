"""Paired topic and optional rewriting effects under each fixed purchase schedule."""
from value_extraaccount import (np,SEED,SEEDS,TASKS,sha,Path,read,publish,table,monotonic,utc,
             pick,snapshot,TRIAL,CLOSE,result,SPACE,SUBJECTS,REQUESTS,ArgumentParser)
from value_switchcredit import estimate,training,CLOCK,REPS,BLOCKS,time_blocks,evaluator
import value_switchcredit

SCORES=('topic','word','interaction','total','topic_stat_words','topic_model_words')


def panels():
    return [[name+'_panel_'+v for v in SUBJECTS]for name in REQUESTS]


def trace(t):
    d=result(TRIAL,t,CLOSE)
    v=np.array([[pick(d,k)['pred']for k in g]for g in panels()])
    return dict(y=training(t)[d['ix']],n=pick(d,SUBJECTS[0])['p'].shape[-1],pred=v,dates=d['dates'].tolist())


def summarize(t,v,length):
    for j,name in enumerate(REQUESTS):
        for i,k in enumerate(SCORES):
            q=v[:,j,i]
            lo,hi,_=evaluator.bounds(q)
            x,y,_=evaluator.bounds(q,len(REQUESTS)*len(SCORES))
            yield dict(task=t,dates=name,component=k,block=length,f1=float(q[0]),lo=lo,hi=hi,
                          adjusted_lo=x,adjusted_hi=y)


def run():
    tic=monotonic();f=SPACE/CLOSE/'effects.json'
    config=dict(code=sha(Path(__file__)),source=sha(snapshot(TRIAL,CLOSE)),seed=SEED,seeds=list(SEEDS),
        arms=panels(),software=sha(Path(value_switchcredit.__file__)),blocks=list(BLOCKS),draws=REPS)
    if f.exists():
        assert read(f)['config']==config and read(f)['results']==sha(f.with_suffix('.csv'))
        return
    data={t:trace(t)for t in TASKS};rows=[]
    for b in BLOCKS:
        w=time_blocks({t:d['dates']for t,d in data.items()},CLOCK,b,REPS)
        total=0.
        for t,d in data.items():
            metrics=estimate(d,w[t]);total+=metrics
            rows.extend(summarize(t,metrics,b))
        total/=len(TASKS)
        rows.extend(summarize('equal7',total,b))
    publish(f,dict(config=config,results=table(f.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    ArgumentParser().parse_args();run()
