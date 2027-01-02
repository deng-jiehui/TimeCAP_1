"""Which part of a fixed-cost order mattered? Recombine archived responses, not fresh model output."""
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

DIR=OUT/'diagnosis'/'routeattribution'
EXCHANGE='switchreader'
PARTS=('document','passage','first_reader','second_reader','last_topic','last_words','last_direction')
FINAL=(PAIR,QUESTION,TERM,TRUE)


def name(bits):
    j=''.join('a' if x else 'm' for x in bits[:4])
    return j[:2]+'_'+j[2:]+'_'+str(bits[4])


def design():
    # Treat the last intervention as a unit and subdivide its contribution along
    # the only available sequence of intermediate predictions.
    order=[name((*s,j))for s in product(range(2),repeat=4)for j in range(4)]
    w=np.zeros((len(PARTS),len(order)))
    routes=tuple(permutations(range(5)))
    for route in routes:
        h=[0]*5
        for k in route:
            for j in ([k]if k<4 else range(k,7)):
                w[j,order.index(name(h))]-=1.
                h[k]+=1
                w[j,order.index(name(h))]+=1.
        assert name(h)==order[-1]
    w/=len(routes)
    np.testing.assert_allclose(w.sum(0),np.eye(len(order))[-1]-np.eye(len(order))[0],atol=1.e-14)
    np.testing.assert_allclose(w.sum(1),0.,atol=1.e-14)
    parts=dict(zip(PARTS,w,strict=True))
    parts.update(retrieved=w[:2].sum(0),interpretation=w[2:4].sum(0),last=w[4:].sum(0))
    return order,{k:tuple(map(float,v))for k,v in parts.items()}


def contrast():
    return [('aa_aa_3','mm_mm_0'),('aa_aa_3','mm_aa_3'),('aa_mm_0','mm_mm_0'),
            ('aa_aa_3','aa_mm_3'),('mm_aa_0','mm_mm_0'),('aa_aa_3','aa_aa_0'),
            ('mm_mm_3','mm_mm_0'),('aa_aa_3','aa_aa_2'),('aa_aa_2','aa_aa_1'),
            ('aa_aa_1','aa_aa_0'),('aa_aa_3',PRIMARY),('aa_aa_3',PRIOR)]


def collect(t,order):
    d=result(EXCHANGE,t,CLOSE)
    last=result(MODEL,t,CLOSE)
    locked=result(JOINT,t,CLOSE)
    z=prior(t,CLOSE)
    for u in (d,last,locked):
        for k in ('ids','times','ix'):np.testing.assert_array_equal(z[k],u[k])
        for k in ('p','pred'):np.testing.assert_array_equal(pick(u,PRIMARY)[k],z[k])
    reference={order[-1]:EQUAL,order[0]:MECHANICAL,'aa_aa_0':'late_auto_even','mm_mm_3':'early_auto_even'}
    cells={};distinct={}
    for label in order:
        reader,step=label.rsplit('_',1)
        left=pick(d,reader);right=pick(last,FINAL[int(step)])
        key=(left['p'].tobytes(),right['p'].tobytes())
        if key not in distinct:distinct[key]=combine(z,left,right)
        u=distinct[key]
        if label in reference:
            for k in ('p','pred'):
                np.testing.assert_allclose(u[k],pick(locked,reference[label])[k],rtol=0.,atol=1.e-12)
        cells[label]=u
    for a in (PRIMARY,PRIOR):cells[a]=pick(locked,a)
    print(t,len(distinct),len({u['pred'].tobytes()for u in cells.values()}),flush=True)
    return align(d,cells)


def summarize():
    tic=monotonic()
    order,directions=design()
    spec=dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stage=CLOSE,steps=list(FINAL),
          primary=[list(q)for q in contrast()],cells=order,directions={k:list(v)for k,v in directions.items()},
          blocks=list(BLOCKS),reps=REPS,cost='same requests, matched number of readings and measured cells',
          inputs={t:sha(mark(t,CLOSE))for t in (EXCHANGE,MODEL,JOINT)},
          sources=[sha(Path(v.__file__))for v in (value_pairs,value_topicunion,factorial)])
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
