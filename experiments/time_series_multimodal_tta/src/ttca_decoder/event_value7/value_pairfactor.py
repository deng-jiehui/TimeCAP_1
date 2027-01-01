"""Actual paired revision-search effects on a fixed decision calendar. All unserved dates retain the original forecast."""
from value_pairreader import (TRIAL,TASKS,SEED,SEEDS,PRIMARY,PRIOR,CLOUD,RECEIPTS as LEDGER,mark,pick,result,
        read,publish,table,monotonic,utc,sha,Path,np,CLOSE,ArgumentParser,FACTOR,ASSIGNED,SHARED,FACT,
        CUE,UPDATED,MAIN,effects)
from value_family import evaluate
from value_switchcredit import estimate,training,CLOCK,REPS,BLOCKS,time_blocks,evaluator
import value_switchcredit

SCORES=('topic','rewrite','interaction','total','topic_initial_words','topic_rewritten')
ORDER=(MAIN,UPDATED,FACT+CUE,FACT)
AVAILABILITY=(SHARED,ASSIGNED)


def schedules():
    for base in (PRIMARY,PRIOR,CLOUD):
        for owner in FACTOR:
            for ready in AVAILABILITY:
                yield (base,owner,ready),[base+'_'+owner+'_'+ready+'_'+k for k in ORDER]


def sample(t):
    d=result(TRIAL,t,CLOSE)
    suites=[[pick(d,k)for k in group]for label,group in schedules()]
    for i,((_,_,ready),_)in enumerate(schedules()):
        if ready=='common':
            for a in suites[i][1:]:
                for k in ('asked','observed'):np.testing.assert_array_equal(a[k],suites[i][0][k])
    pred=np.asarray([[arm['pred']for arm in suite]for suite in suites])
    return dict(y=training(t)[d['ix']],pred=pred,n=d['p'].shape[-1],dates=d['dates'].tolist())


def report(t,score,block):
    for i,((base,calendar,ready),_)in enumerate(schedules()):
        for j,name in enumerate(SCORES):
            v=score[:,i,j]
            lo,hi,_=evaluator.bounds(v)
            x,y,_=evaluator.bounds(v,len(SCORES)*len(list(schedules())))
            yield dict(task=t,prior=base,owner=calendar,group=ready,block=block,component=name,
                   f1=float(v[0]),lo=lo,hi=hi,adjusted_lo=x,adjusted_hi=y)


def run():
    start=monotonic();f=LEDGER/CLOSE/'factor.json'
    cfg=dict(seed=SEED,seeds=list(SEEDS),hash=sha(mark(TRIAL,CLOSE)),script=sha(Path(__file__)),
          tool=sha(Path(value_switchcredit.__file__)),groups=[g for k,g in schedules()],reps=REPS,blocks=list(BLOCKS))
    if f.exists():
        assert read(f)['spec']==cfg and read(f)['table']==sha(f.with_suffix('.csv'))
        return
    d={t:sample(t)for t in TASKS};rows=[]
    for b in BLOCKS:
        w=time_blocks({t:u['dates']for t,u in d.items()},CLOCK,b,REPS)
        total=0.
        for t,s in d.items():
            a=estimate(s,w[t])
            total+=a
            rows.extend(report(t,a,b))
        total/=len(TASKS)
        rows.extend(report('equal7',total,b))
        if b==BLOCKS[0]:
            for j,(k,_)in enumerate(schedules()):print(k,*np.round(total[0,j]*100,5),flush=True)
    publish(f,dict(spec=cfg,table=table(f.with_suffix('.csv'),rows),seconds=monotonic()-start,utc=utc()))


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('step',choices=('components','inference'))
    if parser.parse_args().step=='components':run()
    else:evaluate(TRIAL,'mechanism',effects())
