"""Cost-matched attribution conditional on an identical strong report, with an unchanged reader exchange."""
from value_data import (TASKS,SEED,SEEDS,OUT,training,sha,Path,read,publish,table,np,
                        ArgumentParser,monotonic,utc)
from value_trials import result,pick,mark
from value_topicunion import (EQUAL,MECHANICAL,TRIAL as JOINT,MODEL,CLOSE,PAIR,TERM,QUESTION,TRUE,
                             combine,prior,PRIMARY,PRIOR)
from value_pairs import align,save_summary,REPS,BLOCKS,evaluator
from unittest.mock import patch
from itertools import permutations,product
import value_factorials as factorial
import value_pairs,value_topicunion

import value_routeattribution as route
import value_strongbed as common
from value_routeattribution import (EXCHANGE,PARTS,FINAL,name,design,contrast)

DIR=OUT/'diagnosis'/'increment_after_mean'


def collect(t,order):
    d=route.collect(t,order)
    prior_=prior(t,CLOSE)
    g=result(common.TRIAL,t,CLOSE)
    reference={'aa_aa_3':common.FULL,'mm_mm_0':common.AUTO,
          'aa_aa_0':common.EARLY,'mm_mm_3':common.LATER}
    out={}
    for k in ('ids','times','ix'):np.testing.assert_equal(d[k],g[k])
    same=pick(g,common.MEAN)
    for j,name_ in enumerate(d['arms']):
        x={k:d[k][j]for k in ('pred','p')}
        v=combine(prior_,x,same)if name_ in order else x
        if name_ in reference:
            for k in x:np.testing.assert_allclose(v[k],pick(g,reference[name_])[k],atol=1.e-12,rtol=0.)
        out[name_]=v
    return align(d,out)


def summarize():
    tic=monotonic()
    order,directions=design()
    spec=dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stage=CLOSE,steps=list(FINAL),
          primary=[list(q)for q in contrast()],cells=order,directions={k:list(v)for k,v in directions.items()},
          blocks=list(BLOCKS),reps=REPS,cost='same requests, matched number of readings and measured cells',
          inputs={t:sha(mark(t,CLOSE))for t in (EXCHANGE,MODEL,JOINT,common.TRIAL)},
          sources=[sha(Path(v.__file__))for v in (value_pairs,value_topicunion,factorial,route,common)])
    if (DIR/'complete.json').exists():
        m=read(DIR/'complete.json');assert m['spec']==spec
        for k,v in m['files'].items():assert sha(DIR/(k+'.csv'))==v
        return
    assert not (OUT/'frozen.json').exists()
    arrays={t:collect(t,order)for t in TASKS}
    truth={t:training(t)[d['ix']]for t,d in arrays.items()}
    with patch.multiple(factorial,ARMS=tuple(order),DIRECTIONS=directions):
        out=factorial.comparisons(arrays,truth,pairs=contrast())
    for r in out['factorial']+out['paired']:
        if r['block']==BLOCKS[0]and r['task']=='equal7':
            print(r['effect'] if 'effect'in r else r['left']+' '+r['right'],
                  *(round(r[k]*100,4)for k in ('f1','f1_lo','f1_hi','f1_adjusted_lo','f1_adjusted_hi','auroc')),
                  r.get('fixes',''),r.get('harms',''),r.get('mcnemar_p',''))
    for b in BLOCKS:
        for t in (*TASKS,'equal7'):
            rr=[r for r in out['factorial']if r['block']==b and r['task']==t]
            ref=next(r for r in out['paired']if r['block']==b and r['task']==t)
            for k in ('f1','brier','auroc','kappa'):
                np.testing.assert_allclose(sum(r[k]for r in rr if r['effect']in PARTS),ref[k],atol=1.e-11)
    save_summary(DIR,out,spec,tic)


if __name__=='__main__':
    ArgumentParser().parse_args()
    summarize()
