"""Joint uncertainty for the two feedback stages, with identical resampled times in all four cells."""
from value_warrantseq import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
      ArgumentParser,BOTH,NO_TOPIC,NO_WORD,NEITHER,NUMERIC,TARGET,QUERY,primary,CLOSE,RUN,mark,result,pick)
from value_data import OUT,training
from value_family import pairs,BASE
from value_pairs import align,save_summary,REPS,BLOCKS,evaluator
from unittest.mock import patch
import value_factorials as factorial
from value_repack import TRIAL
import value_pairs,value_warrantseq,value_substitute

GROUPS={'feedback':(NEITHER,NO_TOPIC,NO_WORD,BOTH),'generation':(NUMERIC,QUERY,TARGET,BOTH)}
ORDER=list(dict.fromkeys(k for labels in GROUPS.values()for k in labels))
MARGINS=len(GROUPS)*len(factorial.DIRECTIONS)
ORIGINAL=factorial.cross


def joint(panel,names,count):
    for group,labels in GROUPS.items():
        with patch.object(factorial,'ARMS',labels):
            for x in ORIGINAL(panel,names,MARGINS):
                yield x|dict(effect=group+'_'+x['effect'])


def contrast():
    now=monotonic()
    effects=pairs(value_substitute.primary(value_warrantseq))
    names=list(dict.fromkeys(name for group in effects for name in group))
    spec=dict(stage=CLOSE,trial=TRIAL,definition=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
             cells={k:list(a)for k,a in GROUPS.items()},direct=[list(v)for v in effects],base=sha(mark(TRIAL,CLOSE)),
             costs=sha(RUN/CLOSE/'complete.json'),blocks=list(BLOCKS),replicas=REPS,
             family='paired and six factorial contrasts adjusted separately. History for development only.',
             code=[sha(Path(v.__file__))for v in (value_warrantseq,value_substitute,factorial,value_pairs,evaluator)])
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
    with patch.object(factorial,'cross',joint):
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
