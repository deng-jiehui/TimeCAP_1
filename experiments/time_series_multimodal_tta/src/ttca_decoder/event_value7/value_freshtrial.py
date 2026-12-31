"""Change only the search interval on the stronger, unmodified routine re-reader."""
from value_receipts import (OUT,TASKS,SEEDS,Path,read,np,sha,digest,posterior,revision,condition,
      monotonic,utc,publish,table,strict,source_free,absent,ArgumentParser,BASE,defaultdict)
from value_frontier import panel,view,BASE as STANDARD,STATS
from value_views import projected,mark
from value_experience import header,held
from value_memory import lookup
from value_trials import freeze,review_calibration,mark as trialmark
from value_last import receipt
import value_frontier,value_memory,value_experience,value_last

NAME='frontier'
MIX=.125
SCALE=.5
ARMS=('history','target','initial','different','public')
MODES=('combined','now','old','prior_mean','title','centered')


def apply(z,j,mode):
    requested=np.full_like(z['pred'],j)
    if mode=='title':
        d=header(z,requested)
        strict(z,d)
        return d
    actual=held(z,requested,requested>=0)
    ok,history,current,previous=lookup(z,actual)
    delta=dict(combined=history+MIX*(current-history),now=current,old=history+MIX*(previous-history),
           prior_mean=history,centered=current-history)[mode]
    # Opened at this origin, with no contribution from other query arms.
    allowed=np.where(ok[...,None],SCALE*delta,0.)
    d=revision(z['p'],allowed,1.)
    q=condition(z['p'],d)
    step=(np.ptp(d,axis=-1)>0)*SCALE
    # If every class has identical support the state must be kept exactly.
    q=np.where((step>0)[...,None],q,z['p'])
    ans=dict(p=q,pred=posterior(z,q),step=step,asked=requested>=0,request=actual,observed=ok)
    strict(z,ans)
    return ans


def cases(t,stage):
    strong=source_free(t,stage,BASE)
    yield 'routine',absent(strong)
    current,labels=panel(t,stage)
    wide=projected(t,stage)
    assert labels==read(mark(stage,STANDARD))['arms']==list(ARMS)
    np.testing.assert_array_equal(current['wording'],wide['wording'])
    for origin,b in (('recent',current),('broad',wide)):
        np.testing.assert_array_equal(b['ids'],strong['ids'])
        z=dict(b,p=strong['p'],pred=strong['pred'])
        for j,key in enumerate(labels):
            for mode in MODES:
                yield '_'.join([origin,key,mode]),apply(z,j,mode)


def inspect(stage):
    flag=trialmark(NAME,stage)
    path=flag.parent/'origin_report.json'
    if path.exists():
        assert read(path)['inputs']==sha(flag)
        return
    rows=[]
    for t in TASKS:
        curr,names=panel(t,stage)
        old=projected(t,stage)
        for kind,z in [('recent',curr),('broad',old)]:
            for j,n in enumerate(names):
                valid=z['status'][:,j]=='search'
                seen=z['time'][valid,j]
                age=(z['times'][valid]-seen)/3600.
                age_median=float(np.median(age))if len(age)else None
                rows.append(dict(task=t,arm=n,mode=kind,n=len(valid),returned=int(valid.sum()),
                    distinct=len(set(z['doc'][valid,j])),empty=int((z['status'][:,j]=='empty').sum()),
                    age_hours=age_median,changed=int((curr['passage_id'][:,j]!=old['passage_id'][:,j]).sum()),
                    invalid=int((z['status'][:,j]=='invalid').sum()),stop=int((z['status'][:,j]=='stop').sum())))
    publish(path,dict(inputs=sha(flag),data=table(path.with_suffix('.csv'),rows),utc=utc()))


def run(stage):
    source=dict(initial=sha(receipt(stage)),old=sha(mark(stage,STANDARD)),new=sha(view(stage,STANDARD)),
             code=[sha(Path(m.__file__))for m in (value_frontier,value_memory,value_experience,value_last)],
             comparison=sha(Path(__file__)),anchor=BASE,scale=SCALE,fraction=MIX)
    freeze(NAME,stage,source,lambda t,s:dict(cases(t,s)),restrict=False)
    inspect(stage)
    if stage=='cal':review_calibration(NAME)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    run(p.parse_args().stage)
