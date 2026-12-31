"""Seven fixed tasks, three seeds per trained arm, paired synchronized calendar-block uncertainty."""
from value_data import (SEEDS,SEED,TASKS,sha,publish,table,Path,np,utc,read,monotonic,defaultdict,vote)
from replay_score import evaluator,time_blocks,CLOCK,patch
from itertools import combinations

REPS=20_000
BLOCKS=(8,4,16)
METRICS=evaluator.MEAS


def validate(d,targets,labels):
    assert list(d)==list(TASKS)
    for t,z in d.items():
        n=len(z['ids'])
        assert len(set(z['ids']))==n and n==len(set(z['dates'])) and n==len(targets[t])
        assert labels==tuple(z['arms'])
        assert z['p'].shape[:3]==(len(labels),len(SEEDS),n)
        assert z['pred'].shape==z['p'].shape[:-1]
        assert np.all(np.isfinite(z['p'])) and np.min(z['p'])>=0
        assert np.all(z['times'][1:]>=z['times'][:-1])
        assert set(np.unique(targets[t]))<=set(range(z['p'].shape[-1]))


def align(z,rows):
    return dict(arms=list(rows),**{k:z[k]for k in ('ids','dates','times','ix')},
                **{k:np.stack([v[k]for v in rows.values()])for k in ('p','pred')})


def reference(arrays,targets,primary,secondary=(),reps=REPS,blocks=BLOCKS):
    """'primary' names a family decided before score access. Other comparisons are diagnostic."""
    start=monotonic()
    labels=tuple(arrays[TASKS[0]]['arms'])
    first=tuple(primary)
    compare=tuple(dict.fromkeys([*first,*secondary]))
    assert len(first) and all(a in labels and b in labels and a!=b for a,b in compare)
    validate(arrays,targets,labels)
    dates={t:a['dates'].tolist()for t,a in arrays.items()}
    out=defaultdict(list)
    with patch.multiple(evaluator,ARMS=labels,PAIRS=compare,PRIMARY=first,BLOCKS=blocks,VARIANTS=('fixed',)):
        for length in blocks:
            weights=time_blocks(dates,CLOCK,length,reps)
            total=None
            members=None
            hit=[]
            for t,d in arrays.items():
                panel,individual,correct=evaluator.estimates(d,targets[t],weights[t])
                evaluator.record(out,t,length,panel,individual,correct)
                if total is None:
                    total=panel.copy()
                    members=individual.copy()
                else:
                    total+=panel
                    members+=individual
                hit.append(correct)
            evaluator.record(out,'equal7',length,total/len(TASKS),members/len(TASKS),np.concatenate(hit,axis=1))
            print(utc(),'paired calendar bootstrap',length,reps,round(monotonic()-start,1))
    assert len(out['metrics'])==8*len(labels)
    assert len(out['paired'])==8*len(compare)*len(blocks)
    assert sum(bool(r['primary'])for r in out['paired'])==len(first)
    assert len(out['seeds'])==8*len(labels)*len(SEEDS)
    return dict(out)


def save_summary(dest,outputs,spec,started):
    files={k:table(dest/(k+'.csv'),rows)for k,rows in outputs.items()}
    publish(dest/'complete.json',dict(spec=spec,files=files,utc=utc(),seconds=monotonic()-started))
