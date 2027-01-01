"""Paired uncertainty for deployment pressure, holding both source and query counts aligned."""
from value_data import (OUT,TASKS,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,old,limits)
from value_entrant import informative
from value_assimilate import history,state,posterior
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_backcast import absent
from value_repoll import benchmark
from value_actionloss import CLOSE
from value_purchasestudy import TRIAL as STUDY
from value_invoice import TRIAL as PAIR,FACTOR
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin
from value_pairs import reference as interval,save_summary
from value_panel import batch
from value_memoryscale import METHODS,normalize,load as check_panel
import value_trials,value_pairs,value_memoryscale,gain
from numba import njit
from hashlib import sha256
from value_carryover import WHERE,WINDOW,POLICIES,TIME,BASE,FULL,ISSUED,forecast
import value_carryover
from value_reissue import (TRIAL as LOCKED,ROOT as STRESS,load as pressure,note as tested,experiment)
from value_pairs import align,REPS,BLOCKS
import value_reissue

FAMILY=(('agent_fixed',PRIOR),('agent_fixed',PRIMARY),('direct_actor_fixed','direct_statistical_fixed'),
        ('agent_fixed','date_fixed'),('agent_fixed','auto_fixed'))
PLANS=(ISSUED,FULL)


def calculate(name,pairs,modes,dest):
    tic=monotonic()
    keys=tuple(dict.fromkeys(k for pair in pairs for k in pair))
    terms=[(METHODS[b]+'_'+a,METHODS[b]+'_'+r)for b in modes for a,r in pairs]
    cfg=dict(code=sha(Path(__file__)),source=sha(tested(name,CLOSE)),pairs=terms,blocks=list(BLOCKS),
           repeats=REPS,scoring=sha(Path(value_pairs.__file__)),seed=SEED,seeds=list(SEEDS))
    f=dest/'complete.json'
    if f.exists():
        assert digest(read(f)['spec'])==digest(cfg)
        for k,h in read(f)['files'].items():assert sha(dest/(k+'.csv'))==h
        return
    assert not(OUT/'frozen.json').exists()
    arrays={};labels={}
    for t in TASKS:
        d=pressure(name,t,CLOSE)
        labels[t]=training(t)[d['ix']]
        v={}
        for b in modes:
            for k in keys:
                i=list(d['arms']).index(k)
                v[METHODS[b]+'_'+k]=dict(p=d['p'][i],pred=d['issued'][i,b])
        arrays[t]=align(d,v)
    out=interval(arrays,labels,terms)
    for r in out['paired']:
        if r['task']=='equal7'and r['block']==8:
            print(r['left'],r['right'],*(round(r[k]*100,3)for k in
                ('f1','f1_lo','f1_hi','f1_adjusted_lo','f1_adjusted_hi','auroc')),
                r['fixes'],r['harms'],round(r['mcnemar_p'],5))
    save_summary(dest,out,cfg,tic)


if __name__=='__main__':
    ArgumentParser().parse_args()
    calculate(LOCKED,FAMILY,PLANS,STRESS/LOCKED/CLOSE/'paired')
