"""Paired intervals for a second, pre-specified contrast within a frozen development panel."""
from value_data import OUT,TASKS,SEEDS,sha,Path,read,training,monotonic,ArgumentParser,SEED
from value_pairs import reference,align,save_summary,BLOCKS,REPS
from value_trials import mark,pick,result
import value_pairs,re

HOME=OUT/'diagnosis/interval'


def inspect(name,a,baselines):
    assert all(re.fullmatch(r'[a-z0-9_.-]+',v)and v not in {'.','..'}for v in [name,a,*baselines])
    assert baselines and a not in baselines and len(set(baselines))==len(baselines)
    tic=monotonic();dest=HOME/(name+'_'+a)
    params=dict(study=name,main=a,reference=baselines,source=sha(mark(name,'cal')),
         code=sha(Path(__file__)),analysis=sha(Path(value_pairs.__file__)),blocks=list(BLOCKS),replicas=REPS,
         release='reused development segment only',seed=SEED,seeds=list(SEEDS))
    f=dest/'complete.json'
    if f.exists():
        d=read(f)
        assert d['spec']==params
        for key,v in d['files'].items():assert sha(dest/(key+'.csv'))==v
        return
    assert not (OUT/'frozen.json').exists()
    arrays={};labels={}
    for t in TASKS:
        raw=result(name,t,'cal')
        labels[t]=training(t)[raw['ix']]
        arrays[t]=align(raw,{v:pick(raw,v)for v in [a,*baselines]})
    out=reference(arrays,labels,[(a,v)for v in baselines])
    for r in out['paired']:
        if r['task']=='equal7' and r['block']==8:
            print(a,r['right'],*(round(r[k]*100,3)for k in ('f1','f1_lo','f1_hi','f1_adjusted_lo',
                  'f1_adjusted_hi','auroc')),r['fixes'],r['harms'],round(r['mcnemar_p'],5))
    save_summary(dest,out,params,tic)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('name');p.add_argument('left');p.add_argument('right',nargs='+')
    opt=p.parse_args()
    inspect(opt.name,opt.left,opt.right)
