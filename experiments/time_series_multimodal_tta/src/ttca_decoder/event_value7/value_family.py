"""Simultaneous paired evaluation of several prespecified contrasts in the calibration period."""
from value_data import OUT,TASKS,SEEDS,sha,Path,read,training,monotonic,ArgumentParser,SEED
from value_pairs import reference,align,save_summary,BLOCKS,REPS
from value_trials import mark,pick,result
import value_pairs,re

BASE=OUT/'diagnosis'/'contrast'


def pairs(groups):
    values=[]
    for term in groups:
        a,*others=term.split(',')
        assert others and all(a!=v for v in others)
        values.extend((a,v)for v in others)
    assert values and len({tuple(sorted(a))for a in values})==len(values)
    return values


def evaluate(trial,label,groups):
    effects=pairs(groups)
    variants=list(dict.fromkeys(k for pair in effects for k in pair))
    assert all(re.fullmatch('[a-z0-9_][a-z0-9_-]*',v)for v in [trial,label,*variants])
    folder=BASE/trial/label;start=monotonic()
    declaration=dict(release='training/calibration only',trial=trial,source=sha(mark(trial,'cal')),
        effects=[list(p)for p in effects],algorithm=sha(Path(__file__)),statistics=sha(Path(value_pairs.__file__)),
        blocks=list(BLOCKS),reps=REPS,seed=SEED,seeds=list(SEEDS))
    f=folder/'complete.json'
    if f.exists():
        x=read(f)
        assert x['spec']==declaration
        for k,v in x['files'].items():assert sha(folder/(k+'.csv'))==v
        return
    assert not (OUT/'frozen.json').exists()
    samples={};targets={}
    for t in TASKS:
        a=result(trial,t,'cal')
        targets[t]=training(t)[a['ix']]
        samples[t]=align(a,{k:pick(a,k)for k in variants})
    findings=reference(samples,targets,effects)
    for r in findings['paired']:
        if r['task']=='equal7'and r['block']==BLOCKS[0]:
            print(r['left'],r['right'],*(round(100*r[k],4)for k in
                ('f1','f1_lo','f1_hi','f1_adjusted_lo','f1_adjusted_hi','auroc')),
                r['fixes'],r['harms'],round(r['mcnemar_p'],6))
    save_summary(folder,findings,declaration,start)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('trial');p.add_argument('label')
    p.add_argument('pairs',nargs='+',help='left,right1,right2,...')
    a=p.parse_args();evaluate(a.trial,a.label,a.pairs)
