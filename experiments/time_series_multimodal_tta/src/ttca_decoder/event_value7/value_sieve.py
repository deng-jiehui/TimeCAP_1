"""Calibration comparison of historical genre controls versus the same single-passage hypotheses."""
from value_clauses import (label,fetch,known,ROOT,Path,np,read,sha,utc,digest,publish,metrics,training,
                table,TASKS,SEEDS,monotonic,batch,posterior,condition,revision,defaultdict,OUT,ArgumentParser)
from value_facttrial import prior
from value_unique import topic
from value_views import mark
from value_trials import strict,absent,freeze,review_calibration
from value_routine import keys

LABELS=('target','public','initial','history','different')
WEIGHT=(.5,1.,2.)
SHARP=(1.,1.5)


def convert(base,hit,delta,tau):
    w=revision(base['p'],delta,tau)
    p=condition(base['p'],w,hit.astype(float))
    return p,posterior(base,p)


def screen(policies):
    start=monotonic()
    h=label('cal',policies)
    path=h.parent/'screen/complete.json'
    opts=dict(inputs=sha(h),source=sha(Path(__file__)),seeds=list(SEEDS),scales=list(WEIGHT),power=list(SHARP))
    if path.exists():
        assert read(path)['spec']==opts
        return
    assert not (OUT/'frozen.json').exists()
    if policies:
        routes=['dense/'+((''if k=='standard'else k+'_')+v)
                     for k in policies for v in read(mark('cal',k))['arms']]
    else:
        genres=sorted(set(k.split(':genre/')[1] for t in TASKS for k in known(t,'cal',policies)[0]if ':genre/' in k))
        routes=list(LABELS)+['policy']+['genre/'+k for k in genres]
    items=[]
    outcomes=defaultdict(list)
    for t in TASKS:
        z=batch(t,'cal')
        y=training(t)[z['ix']]
        rule=topic(t,'cal')
        # Missing candidate is a no-op, and still participates in every average.
        base={power:prior(z,power)for power in SHARP}
        for route in routes:
            arm=route
            if route=='policy':arm='genre/'+rule['source']if rule else 'STOP'
            for method in known(t,'cal',policies)[1]:
                hit,value=fetch(t,'cal',method,[arm]*len(y),policies)
                for g,scaled in base.items():
                    original=metrics(z,y,scaled['pred'],scaled['p'])if not hit.any()else None
                    for tau in WEIGHT:
                        if original:score=original
                        else:
                            p,a=convert(scaled,hit,value,tau)
                            score=metrics(z,y,a,p)
                        key=route,method,g,tau
                        items.append(dict(task=t,route=route,method=method,power=g,weight=tau,**score,seen=int(hit.sum())))
                        outcomes[key].append([score[k]for k in ('macro_f1','auroc','brier')])
        print(utc(),t,round(monotonic()-start,2))
    ranks=[]
    for key,u in outcomes.items():
        assert len(u)==len(TASKS)
        v=np.mean(u,0)
        ranks.append(dict(route=key[0],method=key[1],power=key[2],weight=key[3],f1=v[0],auc=v[1],loss=v[2]))
    ranks.sort(key=lambda r:(-r['f1'],-r['auc']))
    for r in routes:
        best=next(s for s in ranks if s['route']==r)
        print(r,best['method'],best['power'],best['weight'],*(round(100*best[k],3)for k in ('f1','auc','loss')))
    files={k:table(path.parent/(k+'.csv'),v)for k,v in [('rank',ranks),('tasks',items)]}
    publish(path,dict(spec=opts,files=files,seconds=monotonic()-start,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--policies',nargs='*',default=[])
    screen(tuple(p.parse_args().policies))
