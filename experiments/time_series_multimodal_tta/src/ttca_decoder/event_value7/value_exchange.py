"""Measure whether acting on the reported value helps beyond blending a second forecast that cannot see it."""
from value_analogue import (bank,report,MODES,STUDY,QPF,TASKS,PARTS,SETUP,SEED,SEEDS,OUT,Path,
     np,sha,digest,read,publish,table,source_free,BASE,posterior,training,brier,metrics,latest,
     strict,lru_cache,utc,monotonic,ArgumentParser,defaultdict,Counter,phases,limit)
from value_editions import priors
from value_widen import panel,report as issues
from value_supplement import combined
from value_consequence import features,similarity
from value_trials import absent
import value_analogue,value_widen

PREFIX=('fit','cal')
ALPHA=(.125,.25,.5)


def single(z,p,m,y,ref):
    q=posterior(z,p)
    assert ref
    score=metrics(z,y,q,p)
    return dict(f1=score['macro_f1'],effect=score['macro_f1']-ref['macro_f1'],auc=score['auroc'],
              saving=ref['brier']-score['brier'],accepted=m.sum(),flip=(q!=z['pred']).sum(),
              fixes=((z['pred']!=y)&(q==y)).sum(),harms=((z['pred']==y)&(q!=y)).sum())


def mix(p,expert,level):
    return np.where(np.asarray(level)[...,None]>0.,
                   p+np.asarray(level)[...,None]*(expert-p),p)


def controls(z,r,method):
    index=latest(z,dict(r,when=r['when'][:,0]))
    current=index.clip(min=0)
    ok=(index>=0)&r['received'][current,0]
    group=ok&r['received'][current,1]
    y=r[method][current,0]
    old=r[method][current,1]
    former=priors(z)
    exact=(former>=0)&ok&ok[former]
    return dict(now=(ok,y),control=(ok,r['blind'][current,0]),
         same=(group,y),older=(group,old),matched=(exact,y),previous=(exact,y[former]))


def audit(stage):
    assert stage in PREFIX
    dest=STUDY/stage/'exploration/complete.json'
    cfg=dict(code=sha(Path(__file__)),predictions=sha(report(stage)),rates=list(ALPHA))
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    tick=monotonic();items=[];sums=defaultdict(list)
    assert not (OUT/'frozen.json').exists()
    for t in TASKS:
        z=source_free(t,stage,BASE)
        y=training(t)[z['ix']]
        p=z['p']
        ref=metrics(z,y,z['pred'],z['p'])
        for name,x in bank(t,stage).items():
            for method in MODES:
                if method=='blind':continue
                group=controls(z,x,method)
                for rate in ALPHA:
                    scores={}
                    for k,(use,new)in group.items():
                        if not use.any():continue
                        q=mix(p,new,rate*use)
                        scores[k]=single(z,q,use,y,ref)
                    if not 'now'in scores:continue
                    row=dict(task=t,method=method,name=name,rate=rate,base=ref['macro_f1'],**scores['now'])
                    for k in ('control','previous','matched','same','older'):
                        for v in ('effect','saving','accepted','flip','fixes','harms'):
                            row[k+'_'+v]=scores[k][v]if k in scores else 0
                    row['value']=row['effect']-row['control_effect']
                    row['date']=row['matched_effect']-row['previous_effect']
                    row['vintage']=row['same_effect']-row['older_effect']
                    row['benefit']=row['saving']-row['control_saving']
                    items.append(row);sums[method,name,rate].append(row)
    scores=[]
    for (method,name,rate),rows in sums.items():
        avg=lambda k:sum(r[k]for r in rows)/len(TASKS)
        total=lambda k:sum(r[k]for r in rows)
        scores.append(dict(method=method,name=name,rate=rate,offered=total('accepted'),fixes=total('fixes'),
            harms=total('harms'),**{k:avg(k)for k in ('effect','value','date','vintage','saving','benefit')}))
    scores.sort(key=lambda x:(-x['effect'],-x['value']))
    for r in scores[:8]:
        print(r['name'],r['method'],r['rate'],*(round(100*r[v],3)for v in
                ('effect','value','date','vintage','saving','benefit')),r['fixes'],r['harms'])
    files={k:table(dest.parent/(k+'.csv'),v)for k,v in [('aggregate',scores),('tasks',items)]}
    publish(dest,dict(spec=cfg,files=files,seconds=monotonic()-tick,utc=utc()))


@lru_cache(21)
def receipts(t,stage):
    z,a,defs=panel(t,stage)
    n,m=a['doc'].shape
    k=z['p'].shape[-1]
    values={key:np.zeros((n,m,k))for key in (*MODES,'earlier')}
    # One searchable table per visible source and passage, never a join across two articles.
    sources=combined()['facts']
    valid=np.zeros((n,m),bool)
    dated=np.zeros_like(valid)
    mapping=defaultdict(list)
    for i,j in zip(*np.nonzero(a['actual']!='')):
        mapping[i,a['doc'][i,j],a['passage'][i,j]].append(j)
    for name,x in bank(t,stage).items():
        for u in np.flatnonzero(x['received'][:,0]):
            i=x['i'][u]
            d=sources[x['ref'][u]]
            cols=mapping.get((i,d['key'],d['passage']))
            if not cols:continue
            assert d['kind']==name and (a['actual'][i,cols]==name).all()and not valid[i,cols].any()
            valid[i,cols]=True
            dated[i,cols]=x['received'][u,1]
            for method in MODES:values[method][i,cols]=x[method][u,0]
            values['earlier'][i,cols]=x['blend'][u,1]
    assert np.array_equal(valid,a['actual']!='')
    for method in MODES:np.testing.assert_allclose(values[method].sum(-1),valid,atol=1.e-8)
    return z,a,defs,dict(**values,eligible=valid,vintage=dated)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PREFIX)
    audit(p.parse_args().stage)
