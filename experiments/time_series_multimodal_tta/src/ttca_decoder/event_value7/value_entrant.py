"""Check the actual frozen incumbent, not the base of an earlier information probe.

The exclusion of single-class periods is kept. Earlier experiments remain unchanged with the
original, stricter controls. New policies record results with and without the legacy restriction.
"""
from value_antecedent import (HOME,OUT,END,SIGN,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
       monotonic,utc,data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,
       training,vote,stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,
       BOUND,absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,terms,STATION,
       ARTICLE,VIEW,MIN,LEVELS,MEASURES,MAXIMUM,KEYS,periods,current,FOLLOW,BILLS,prior,performance,KEYS_,
       previous_indices,score,CONTRACT,frequency,re,groups,series,residual,feedback,prepare,select,match,
       VERSIONS,TOL,project)
from value_foilworth import fast
import value_antecedent,value_lexicon
from value_data import permutation
from value_check import metrics
from value_prospect import eligible as legacy
from value_panel import marker as frozen
from value_last import receipt as receipts
import value_assimilate,value_prospect,value_check,value_data,csv

ROOT=OUT/'discovery/published'
STAMP=ROOT/'preflight.json'


def recipe():
    return dict(code=sha(Path(__file__)),data=sha(SETUP),source=sha(frozen('fit')),
            helpers=[sha(Path(m.__file__))for m in (value_assimilate,value_prospect,value_check,value_data)],
            seed=SEED,seeds=list(SEEDS),cut={t:int(limit(t,'cal'))for t in TASKS},old=sorted(legacy()))


def examine(t):
    z=state(t,'fit');keep=z['end']<limit(t,'cal')
    assert z['end'][keep].max()<limit(t,'cal')
    n=int(keep.sum());k=z['p'].shape[-1]
    y=training(t)[z['ix'][keep]]
    pred=z['pred'][:,keep];p=z['p'][:,keep]
    np.testing.assert_array_equal(posterior(z,z['p']),z['pred'])
    record=metrics(z,y,pred,p);winner=vote(pred,k)
    if len(np.unique(y))==k:
        control=permutation(y,winner,k)
    else:
        control=dict(role='negative control',permutations=0,permutation_p=1.,
                    predicted=np.bincount(winner,minlength=k).tolist())
    key=digest([z['ids'][keep].tolist(),p.tolist(),pred.tolist(),z['times'][keep].tolist()])
    return dict(task=t,n=n,**record,**control,legacy=t in legacy(),fingerprint=key)


def run():
    tic=monotonic();f=STAMP
    if f.exists():informative();return
    assert not (OUT/'frozen.json').exists()
    params=recipe();rows=[]
    for t in TASKS:
        out=examine(t);rows.append(out)
        print(t,out['n'],*(round(out[k],5)for k in ('macro_f1','kappa','ba','auroc','permutation_p')),out['role'])
    publish(f,dict(settings=params,table=table(f.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def informative():
    r=read(STAMP);f=STAMP.with_suffix('.csv')
    assert r['settings']==recipe()and r['table']==sha(f)
    with f.open()as fd:rows=list(csv.DictReader(fd))
    assert [x['task']for x in rows]==list(TASKS)
    return frozenset(x['task']for x in rows if x['role']=='informative')


if __name__=='__main__':ArgumentParser().parse_args();run()
