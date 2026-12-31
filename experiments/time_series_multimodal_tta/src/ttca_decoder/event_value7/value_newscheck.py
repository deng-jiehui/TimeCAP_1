"""Scope of publication changes, calibration only. A fixed feed control still counts every testable case."""
from value_changes import (reports,CHANNELS,VARIANTS,key,panel,execute,DIR,EDITION,batch,posterior,monotonic,
      np,training,sha,read,utc,publish,TASKS,SEEDS,Path,OUT,prior,defaultdict)
from value_check import metrics
from value_data import table

PRIORS=(1.,1.5)
SCALES=(.5,1.,2.)
FOLDER=DIR/'cal'/'publication_value'


def run():
    start=monotonic()
    path=FOLDER/'complete.json'
    models=(True,False)
    cfg=dict(inputs=[sha(key('cal',v))for v in models],seeds=list(SEEDS),code=sha(Path(__file__)),
              powers=list(PRIORS),weights=list(SCALES))
    if path.exists():
        assert read(path)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    grid=defaultdict(dict)
    rows=[];basics={}
    for t in TASKS:
        z=batch(t,'cal')
        y=training(t)[z['ix']]
        for power in PRIORS:
            base=prior(z,power)
            perf=metrics(z,y,base['pred'],base['p'])
            def score(d):return np.array([d[k]for k in ('macro_f1','auroc','brier')])
            basics[t,power]=score(perf)
            if power==PRIORS[0]:print(utc(),t,'fixed',*(round(v*100,3)for v in basics[t,power]))
            for shared in models:
                bank=panel(t,'cal',shared)
                for source,observation in bank.items():
                    for m in CHANNELS:
                        for kind in VARIANTS:
                            method=m+'_'+kind
                            for rate in SCALES:
                                decision=execute(base,bank,source,method,rate)
                                s=metrics(z,y,decision['pred'],decision['p'])
                                v=score(s)-score(perf)
                                grid[source,power,shared,m,kind,rate][t]=v
                                rows.append(dict(task=t,source=source,initial=power,pool=shared,stage=m,kind=kind,
                                       rate=rate,available=int(observation['observed'].sum()),
                                       active=int(observation['active'].sum()),**s,d_f1=v[0],d_auc=v[1],d_loss=v[2]))
    result=[]
    for (s,g,share,mode,kind,w),series in grid.items():
        gain=np.stack([series.get(t,np.zeros(3))for t in TASKS])
        value=np.mean([basics[t,g]for t in TASKS],0)+gain.mean(0)
        result.append(dict(source=s,initial=g,pool=share,stage=mode,kind=kind,rate=w,
               f1=value[0],auc=value[1],loss=value[2],d_f1=gain.mean(0)[0],d_loss=gain.mean(0)[2],
               tasks=len(series),f1_up=int((gain[:,0]>0).sum()),f1_down=int((gain[:,0]<0).sum())))
    result.sort(key=lambda s:(-s['f1'],-s['auc']))
    for source in dict.fromkeys(s['source']for s in result):
        x=next(row for row in result if row['source']==source)
        top=min([v for v in result if v['source']==source],key=lambda v:v['loss'])
        print(source,x['initial'],x['pool'],x['stage'],x['kind'],x['rate'],*(round(x[k]*100,3)
               for k in ('f1','auc','d_f1','d_loss')),'proper',round(top['loss']*100,3))
    reports={k:table(FOLDER/(k+'.csv'),v)for k,v in [('by_task',rows),('grid',result)]}
    publish(path,dict(spec=cfg,reports=reports,seconds=monotonic()-start,utc=utc()))


if __name__=='__main__':run()
