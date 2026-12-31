"""Compare full-assignment retrieval rules and assess availability within the earlier calibration period."""
from value_factmodel import (ROOT,np,SEEDS,TASKS,SPEC,SETUP,read,table,sha,publish,utc,Path,monotonic,
                   training,defaultdict,offers,FAMILIES,batch,fitted,TYPES)
from value_check import metrics,effects
from value_panel import posterior
from value_contrast import condition,center
from value_data import OUT,stats

RESULT=ROOT/'cal/diagnostic'
GRID=(.5,1.,2.,4.)
HEADS=(*TYPES,*(k+'_centered'for k in TYPES))


def signals(arm,z,records,responses):
    seq=[records[u]['options'].get(arm,'') for u in z['ids']]
    k=z['p'].shape[-1]
    delta=np.stack([responses[x][:k]if x else np.zeros(k)for x in seq])
    return center(delta),np.asarray(seq)!=''


def predict(z,d,observed,strength,accepted=None):
    open_=np.broadcast_to(observed,z['pred'].shape)
    gate=open_.copy() if accepted is None else open_&accepted
    p=condition(z['p'],d,strength*gate)
    pred=posterior(z,p)
    assert np.array_equal(p[~gate],z['p'][~gate]) and np.array_equal(pred[~gate],z['pred'][~gate])
    return p,pred


def evaluate():
    flag=RESULT/'complete.json'
    spec=dict(input=sha(ROOT/'cal/complete.json'),code=sha(Path(__file__)))
    if flag.exists():
        assert read(flag)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    start=monotonic()
    records,_=offers('cal')
    summary=defaultdict(list)
    individual=[];seeds=[]
    genres=sorted(set(k for r in records.values()for k in r['options']if k.startswith('genre/')))
    choices=[*FAMILIES,*genres]
    for t in TASKS:
        z=batch(t,'cal')
        y=training(t)[z['ix']]
        scores=fitted(t,'cal')
        for arm in choices:
            for kind in HEADS:
                d,visible=signals(arm,z,records,scores[kind])
                for factor in GRID:
                    p,a=predict(z,d,visible,factor)
                    score=metrics(z,y,a,p)
                    individual.append(dict(task=t,action=arm,head=kind,scale=factor,n=len(y),
                                     matched=int(visible.sum()),**score))
                    summary[arm,kind,factor].append([score[k]for k in ('macro_f1','auroc','brier')])
    rows=[]
    for (action,k,d),v in summary.items():
        f,a,b=np.mean(v,axis=0)
        rows.append(dict(action=action,head=k,scale=d,f1=f,auroc=a,brier=b))
    rows.sort(key=lambda v:(-v['f1'],-v['auroc']))
    for source in choices:
        best=next(r for r in rows if r['action']==source)
        print(source,best['head'],best['scale'],*(round(best[k]*100,3)for k in ('f1','auroc','brier')))
    logs={k:table(RESULT/(k+'.csv'),items)for k,items in [('summary',rows),('tasks',individual)]}
    publish(flag,dict(spec=spec,files=logs,seconds=monotonic()-start,utc=utc(),
            caution='fixed genre is a diagnostic only. No maximum over these choices is an independent estimate.'))


if __name__=='__main__':evaluate()
