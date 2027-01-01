"""A source-level training diagnostic. A catalogue title is not a user-generated query."""
from value_twins import (directory,readings,TASKS,PARTS,FOLDER,OUT,sha,digest,read,publish,table,utc,SEED,SEEDS,
      defaultdict,Counter,lru_cache,monotonic,np,source_free,posterior,condition,revision,training,BASE,metrics,
      brier,receipt_for,KINDS,Path,ArgumentParser)
import value_twins
from value_trials import strict

LEVELS=(.5,1.)
STAGES=('fit','cal')
VERSIONS=('current','previous','matched')


def priors(z):
    return np.searchsorted(z['times'],z['times'],side='left')-1


def latest(z,x):
    """One reproducible title lookup with no availability check beyond this public collection.
    Newest, then stable document ID. Never pick the passage with the largest correction."""
    idx=np.full(len(z['ids']),-1,int)
    if x is not None:
        for j in np.lexsort((x['ref'],x['when'])):
            idx[x['i'][j]]=j
    return idx


def fixed(z,x,rule):
    idx=latest(z,x)
    ok=idx>=0
    delta=np.zeros(z['p'].shape[1:])
    doc=np.full(len(ok),'',dtype='<U64')
    if ok.any():
        delta[ok]=x[rule][idx[ok]]
        doc[ok]=x['ref'][idx[ok]]
    return dict(heard=ok,d=delta,ref=doc)


def old(z,info):
    j=priors(z)
    heard=info['heard']
    assert np.all((j<0)|(z['times'][j]<z['times']))
    aligned=(j>=0)&heard&heard[j]&(info['ref']!=info['ref'][j])
    v=info['d']
    return dict(current=v,previous=np.where(aligned[:,None],v[j],0.),
         matched=np.where(aligned[:,None],v,0.))


def revise(z,x,rate):
    return condition(z['p'],revision(z['p'],x,rate))


def analysis(stage):
    assert stage in STAGES
    marker=FOLDER/stage/'analysis/complete.json'
    cfg=dict(inputs=sha(receipt_for(stage)),code=sha(Path(__file__)),seed=SEED,
             controller=sha(Path(value_twins.__file__)),levels=list(LEVELS))
    if marker.exists():
        assert read(marker)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    start=monotonic()
    details=[];means=defaultdict(list)
    base=[]
    for t in TASKS:
        z=source_free(t,stage,BASE)
        y=training(t)[z['ix']]
        p=z['p']
        mb=metrics(z,y,z['pred'],p)
        base.append(mb['macro_f1'])
        for label,x in readings(t,stage).items():
            for kind in KINDS:
                facts=fixed(z,x,kind)
                possibilities=old(z,facts)
                for rate in LEVELS:
                    row=dict(task=t,stage=stage,family=label,rule=kind,rate=rate,base=mb['macro_f1'],
                         n=len(y),available=int(facts['heard'].sum()))
                    for v,d in possibilities.items():
                        q=revise(z,d,rate)
                        now=posterior(z,q)
                        corrected=(z['pred']!=y)&(now==y)
                        worsened=(z['pred']==y)&(now!=y)
                        score=metrics(z,y,now,q)
                        row[v]=score['macro_f1']-row['base']
                        row['gain_'+v]=mb['brier']-score['brier']
                        if v=='current':
                            row.update(corrected=corrected.sum(),worsened=worsened.sum(),
                                       changed=(now!=z['pred']).sum())
                    row['fresh']=row['matched']-row['previous']
                    row['new_signal']=row['gain_matched']-row['gain_previous']
                    details.append(row)
                    means[label,kind,rate].append(row)
    stats=[]
    for (name,kind,rate),items in means.items():
        value=lambda k:sum(a[k]for a in items)/len(TASKS)
        qty=lambda k:sum(a[k]for a in items)
        stats.append(dict(family=name,rule=kind,rate=rate,n=len(items),heard=qty('available'),
              f1=np.mean(base)+value('current'),delta=value('current'),fresh=value('fresh'),
              brier=value('gain_current'),signal=value('new_signal'),corrected=qty('corrected'),harm=qty('worsened')))
    stats.sort(key=lambda r:(-r['delta'],-r['brier']))
    print(utc(),stage,'start',round(100*np.mean(base),4),'across',len(TASKS))
    for r in stats[:10]:
        print(r['family'],r['rule'],r['rate'],*(round(100*r[k],4)for k in ('f1','delta','fresh','brier','signal')),
               r['corrected'],r['harm'])
    files={k:table(marker.parent/(k+'.csv'),rows)for k,rows in [('aggregate',stats),('tasks',details)]}
    publish(marker,dict(spec=cfg,outputs=files,utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=STAGES)
    analysis(p.parse_args().stage)
