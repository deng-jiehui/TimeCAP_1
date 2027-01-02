"""Joint uncertainty for the two feedback stages, with identical resampled times in all four cells."""
from value_publicationtrial import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
      ArgumentParser,NO_PROOF,NO_TOPIC,NO_WORD,NEITHER,primary,TRIAL,CLOSE,RUN,mark,result,pick)
from value_data import OUT,training
from value_family import pairs,BASE
from value_pairs import align,save_summary,REPS,BLOCKS,evaluator
from unittest.mock import patch
import value_factorials as factorial
import value_pairs,value_publicationtrial

ORDER=(NEITHER,NO_TOPIC,NO_WORD,NO_PROOF)


def contrast():
    now=monotonic()
    effects=pairs(primary())
    names=list(dict.fromkeys(name for group in effects for name in group))
    spec=dict(stage=CLOSE,trial=TRIAL,definition=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
             cells=list(ORDER),direct=[list(v)for v in effects],base=sha(mark(TRIAL,CLOSE)),
             costs=sha(RUN/CLOSE/'complete.json'),blocks=list(BLOCKS),replicas=REPS,
             family='paired and three factorial contrasts adjusted separately. History for development only.',
             code=[sha(Path(v.__file__))for v in (value_publicationtrial,factorial,value_pairs,evaluator)])
    stage=BASE/TRIAL/'factor';f=stage/'complete.json'
    if f.exists():
        t=read(f);assert t['spec']==spec
        for k,v in t['files'].items():assert sha(stage/(k+'.csv'))==v
        return
    assert not (OUT/'frozen.json').exists()
    arrays={};targets={}
    for task in TASKS:
        data=result(TRIAL,task,CLOSE)
        arrays[task]=align(data,{n:pick(data,n)for n in names})
        targets[task]=training(task)[data['ix']]
    with patch.object(factorial,'ARMS',ORDER):
        summary=factorial.comparisons(arrays,targets,pairs=effects)
    for r in summary['factorial']+summary['paired']:
        if r['block']==BLOCKS[0] and r['task']=='equal7':
            label=r['effect']if 'effect'in r else r['left']+' '+r['right']
            print(label,*(round(r[k]*100,4)for k in ('f1','f1_lo','f1_hi','f1_adjusted_lo','f1_adjusted_hi','auroc')),
                  r.get('fixes',''),r.get('harms',''),r.get('mcnemar_p',''))
    save_summary(stage,summary,spec,now)


if __name__=='__main__':
    ArgumentParser().parse_args()
    contrast()
