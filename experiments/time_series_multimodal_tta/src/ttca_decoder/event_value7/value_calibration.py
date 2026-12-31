"""Pure probability sharpening and matched evidence controls. Calibration is exploratory."""
from value_data import (OUT,TASKS,SEEDS,read,sha,Path,digest,publish,training,utc,np,monotonic,
                        ArgumentParser,table,stats)
from value_panel import batch,marker,posterior,PROMPTS
from value_contrast import condition
from value_memory import lookup,TAU
from value_check import metrics,effects
from collections import defaultdict

FOLDER=OUT/'diagnosis/decision'
EXPONENTS=(.5,.8,1.,1.25,1.5,2.,3.)
CORRECTION=(0.,.125,.25,.5,1.)


def forecast(z,g,context=None,fraction=None):
    p=z['p']
    delta=(g-1)*np.log(np.maximum(p,1.e-12))
    if context is not None:
        found,bias,x,_=context
        diff=TAU*(bias+fraction*(x-bias))
        if fraction>0:
            # Matched treatment across all query methods, including the exact no-information fallback.
            diff=np.where((found&np.any(x!=0,axis=-1))[:,:,None],diff,0.)
        delta+=diff
    q=condition(p,delta)
    return q,posterior(z,q)


def run():
    start=monotonic()
    mark=FOLDER/'complete.json'
    if mark.exists():
        assert read(mark)['source']==sha(Path(__file__))
        return
    assert not (OUT/'frozen.json').exists()
    stage='cal'
    result=[]
    avg=defaultdict(list)
    for t in TASKS:
        z=batch(t,stage)
        y=training(t)[z['ix']]
        for j,label in enumerate((*PROMPTS,'none')):
            context=lookup(z,np.full_like(z['pred'],j)) if label!='none' else None
            for f in (CORRECTION if context is not None else (0.,)):
                for g in EXPONENTS:
                    q,a=forecast(z,g,context,f)
                    score=metrics(z,y,a,q)
                    avg[label,g,f].append([score['macro_f1'],score['auroc'],score['brier']])
                    result.append(dict(task=t,query=label,exponent=g,fraction=f,**score))
    ranked=[]
    for k,d in avg.items():
        score=np.mean(d,0)
        pop=np.stack(d)
        jack=np.stack([np.delete(pop,i,axis=0).mean(0)for i in range(len(pop))])
        ranked.append(dict(query=k[0],exponent=k[1],fraction=k[2],f1=score[0],auroc=score[1],
                            brier=score[2],worst_leave_one=float(jack[:,0].min())))
    ranked=sorted(ranked,key=lambda r:(-r['f1'],-r['auroc']))
    for label in (*PROMPTS,'none'):
        r=next(v for v in ranked if v['query']==label)
        print(label,r['exponent'],r['fraction'],*(round(r[k]*100,3)for k in ('f1','auroc','brier')))
    refs={key:table(FOLDER/(key+'.csv'),rows) for key,rows in [('ranking',ranked),('tasks',result)]}
    publish(mark,dict(source=sha(Path(__file__)),cal=sha(marker(stage)),files=refs,
                    seeds=list(SEEDS),seconds=monotonic()-start,utc=utc(),exploratory=True))


if __name__=='__main__':run()
