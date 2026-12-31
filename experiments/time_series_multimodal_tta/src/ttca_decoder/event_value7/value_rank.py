"""How much does today's article move the forecast relative to earlier forecasts with real articles?"""
from value_data import np,SEEDS,TASKS,OUT,Path,sha,publish,read,training,table,utc,monotonic,ArgumentParser
from value_panel import posterior
from value_contrast import condition,center,logcontrast
from value_check import metrics
from scipy.special import logit
from collections import defaultdict

HALF=8.
SCALE=(.125,.25,.5,1.,2.)
GRID=(1.,1.5)
EPS=1.e-12


def increment(p,change,times,available):
    """Past-only rank displacement on each pair of outcomes. Never changes a constant likelihood ratio."""
    n,k=p.shape
    yes=available.astype(bool)
    result=np.zeros_like(p,float)
    history=(times[:,None]>times[None,:]) & yes[:,None] & yes[None,:]
    total=history.sum(1)
    lp=np.log(p+EPS)
    for u in range(k):
        for v in range(u+1,k):
            base=lp[:,u]-lp[:,v]
            delta=change[:,u]-change[:,v]
            old=base[:,None]-base[None,:]
            gap=delta[:,None]-delta[None,:]
            new=old+gap
            def odds(diff):
                ahead=((diff>0)&history).sum(1)+.5*((diff==0)&history).sum(1)
                return logit((ahead+HALF)/(total+2*HALF))
            d=(odds(new)-odds(old))/k
            result[:,u]+=d
            result[:,v]-=d
    assert np.isfinite(result).all()
    return result


def change(p,delta,times,ok,rate):
    return np.stack([increment(a,d*rate,times,o)for a,d,o in zip(p,delta,ok,strict=True)])


def bounded(x):
    width=np.ptp(x,axis=-1,keepdims=True)
    return x/np.maximum(1.,width/np.log(3.))


def update(z,base,flow,observe):
    adjustment=bounded(flow)
    q=condition(base,adjustment,np.asarray(observe,float))
    assert np.array_equal(q[~observe],base[~observe])
    return q,posterior(z,q)

def pathways(t,z):
    from value_unique import topic,values
    from value_routine import keys,surprise
    from value_witness import known,aligned
    # All records selected by a single explicit question. The reading rule is learned earlier.
    item=topic(t,'cal')
    issued,docs=aligned('cal')
    all_scores=known(t,'cal')
    for q in ('target','initial','public','recurring'):
        which=q if q!='recurring' else ('genre/'+item['source']if item else 'not-issued')
        ptr=keys(z,issued,which)
        for metric in ('independent_joint','independent_units','increment_joint','independent_header'):
            raw=surprise(z,all_scores[metric],ptr)
            valid=np.array([bool(k)for k in ptr])
            yield q+'_'+metric,np.broadcast_to(raw,z['p'].shape),np.broadcast_to(valid,z['pred'].shape)
    for j,tag in enumerate(('history','target','initial','different','public')):
        valid=z['doc'][:,j]!=''
        raw=logcontrast(z['body'][:,j],z['title'][:,j])
        yield tag+'_reader',np.broadcast_to(raw,z['p'].shape),np.broadcast_to(valid,z['pred'].shape)
    if item:
        x,good=values(z,item,'cal')
        c=item['complete']
        d=np.nan_to_num((x-c['average'])/c['scale'])[:,None]*np.array(c['value'])
        ok=good&np.isfinite(x)
    else:
        d=np.zeros(z['p'].shape[1:])
        ok=np.zeros(len(d),bool)
    yield 'recurring_single',np.broadcast_to(d,z['p'].shape),np.broadcast_to(ok,z['pred'].shape)


def run():
    from value_witness import receipt
    from value_views import projected,mark,BASE
    from value_unique import path
    tick=monotonic()
    dest=OUT/'diagnosis/displacement'
    note=dest/'complete.json'
    cfg=dict(script=sha(Path(__file__)),probes=sha(path('cal')),reader=sha(receipt('cal')),
        publications=sha(mark('cal',BASE)),calibration=True,half=HALF)
    if note.exists():
        assert read(note)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    summary=defaultdict(list);rows=[]
    for t in TASKS:
        z=projected(t,'cal')
        y=training(t)[z['ix']]
        base={g:condition(z['p'],(g-1.)*np.log(z['p']+EPS))for g in GRID}
        for method,delta,ok in pathways(t,z):
            available=ok&np.any(delta!=0.,axis=-1)
            for a in SCALE:
                flow=change(z['p'],delta,z['times'],available,a)
                for g in GRID:
                    for tag,x in (('rank',flow),('plain',delta*a)):
                        q,a_=update(z,base[g],x,available)
                        v=metrics(z,y,a_,q)
                        rows.append(dict(task=t,reader=method,rate=a,control=g,form=tag,**v))
                        summary[method,a,g,tag].append([v['macro_f1'],v['auroc'],v['brier']])
        print(utc(),t,len(rows),round(monotonic()-tick,1))
    group=[]
    for (method,a,g,tag),arr in summary.items():
        f,r,b=np.mean(arr,0)
        group.append(dict(reader=method,rate=a,control=g,form=tag,f1=f,auroc=r,brier=b))
    group.sort(key=lambda d:(-d['f1'],-d['auroc']))
    for tag in ('rank','plain'):
        for g in GRID:
            report=[(v['reader'],v['rate'],round(100*v['f1'],3),round(100*v['auroc'],3))
                    for v in group if v['form']==tag and v['control']==g]
            print(tag,g,report[:3])
    h={k:table(dest/(k+'.csv'),r)for k,r in [('tasks',rows),('overall',group)]}
    publish(note,dict(spec=cfg,files=h,seconds=monotonic()-tick,utc=utc()))


if __name__=='__main__':run()
