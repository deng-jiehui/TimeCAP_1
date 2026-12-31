"""Calibration-only comparison of single-article, automatic fixed publisher and question baselines."""
from value_witness import (np,OUT,SEEDS,TASKS,sha,read,publish,Path,known,receipt,training,table,
                    utc,monotonic,batch,aligned,condition,posterior)
from value_check import metrics,effects
from value_unique import topic
from value_schemas import revision
from value_trials import absent
from value_index import PROMPTS
from collections import defaultdict
import value_unique


def keys(z,records,option):
    return [records[uid]['options'].get(option,'')for uid in z['ids']]


def surprise(z,scores,pointers):
    empty=np.zeros(z['p'].shape[-1])
    return np.stack([scores.get(p,empty)for p in pointers])


def run():
    stage='cal'
    start=monotonic()
    folder=receipt(stage).parent/'comparison'
    report=folder/'complete.json'
    cfg=dict(model=sha(receipt(stage)),policy=sha(value_unique.path(stage)),source=sha(Path(__file__)))
    if report.exists():
        assert read(report)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    records,docs=aligned(stage)
    families=sorted({f for e in records.values()for f in e['options']if f.startswith('genre/')})
    opts=[*PROMPTS,'public','read_by_prior',*families]
    rows=[];summary=defaultdict(list)
    for t in TASKS:
        z=batch(t,stage);p=z['p']
        y=training(t)[z['ix']]
        predictions=known(t,stage)
        policy=topic(t,stage)
        for option in opts:
            cmd=option
            if option=='read_by_prior':cmd='genre/'+policy['source']if policy else 'skip'
            actual=keys(z,records,cmd)
            for name,values in predictions.items():
                delta=surprise(z,values,actual)
                for scale in (.5,1.,2.):
                    q=condition(p,revision(p,delta,scale))
                    a=posterior(z,q)
                    scores=metrics(z,y,a,q)
                    rows.append(dict(task=t,query=option,score=name,scale=scale,**scores,
                        changed=np.mean((a!=z['pred']).sum(-1)),n=len(y),read=sum(map(bool,actual))))
                    summary[option,name,scale].append([scores['macro_f1'],scores['auroc'],scores['brier']])
        print(utc(),t,round(monotonic()-start,1))
    ranked=[]
    for (o,k,s),values in summary.items():
        x=np.mean(values,axis=0)
        ranked.append(dict(offer=o,score=k,scale=s,f1=x[0],auroc=x[1],brier=x[2]))
    ranked.sort(key=lambda x:(-x['f1'],-x['auroc']))
    for opt in opts:
        best=next(v for v in ranked if v['offer']==opt)
        print(opt,best['score'],best['scale'],*(round(best[k]*100,3)for k in ('f1','auroc','brier')))
    reports={k:table(folder/(k+'.csv'),v)for k,v in [('by_task',rows),('calibration',ranked)]}
    publish(report,dict(spec=cfg,files=reports,utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':run()
