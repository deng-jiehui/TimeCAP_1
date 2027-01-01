"""For a fixed probability sequence isolate displaced decisions due to rolling allocation.
A diagnostic outside the fixed decoder protocol. Never merge this with trial tables.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_last import receipt as records
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_partition import (load as terms,mark as inventory,inventory as sources,brief)
from value_purchasestudy import TRIAL as OLDER
from value_stipulate import TRIAL as AUTOMATIC
from value_skills import logits
from scipy.special import softmax
from itertools import product,chain
import value_assimilate,value_trials,value_last,value_partition,value_repoll,value_backcast
from value_firmness import (PRIMARY,INCUMBENT,PRIOR,origin)
from value_pagebid import deliver
from value_joincheck import reader,mask,DESK,BOOK,path,cfg,SOURCES,DEPTHS
from value_atlas import bank
from value_units import calibrated,temperature
import value_firmness,value_pagebid,value_joincheck,value_units
from scipy.special import expit,logit,ndtri
from scipy.stats import rankdata
from itertools import combinations
import csv
from value_rankscope import TRIAL as SOURCE,FIRST,RULES,HOME as AREA
from value_data import old,Engine,coefficients
from value_pairs import reference as interval,save_summary
from value_panel import batch
from value_leadproof import TRIAL as GROUND
import value_rankscope,batch_decision,value_pairs,value_leadproof
from hashlib import sha256

ROOT=AREA/'state'
SNAP=ROOT/'panel.json'
RESULT=ROOT/'metrics.json'
METHODS=('fixed','outcomes','feedback')
NEGATIVE='raw'
COST='agreed'
REP=20_000
SELECTION=('prior','mixed','percentile','odds')
TARGETS=('routine','strict','agent')


def panel(t):
    v=result(SOURCE,t,CLOSE)
    d=result(GROUND,t,CLOSE)
    np.testing.assert_array_equal(v['ids'],d['ids'])
    z=batch(t,CLOSE)
    np.testing.assert_array_equal(z['ids'],v['ids'])
    pool={NEGATIVE:dict(p=z['p'],pred=z['pred'])}
    for k in TARGETS:pool[k]=pick(v,k)
    for name in SELECTION:
        for variant in ('absent','present'):
            pool[name+'_'+variant]=pick(v,'routine_'+FIRST+'_'+name+'_'+variant)
    pool['strict_odds']=pick(v,'strict_'+FIRST+'_odds_present')
    pool['agent_odds']=pick(v,'agent_'+FIRST+'_odds_present')
    pool[COST]=pick(d,COST)
    return dict(ids=v['ids'],ix=v['ix'],times=v['times'],dates=v['dates']),pool


def normalize(p):
    assert np.isfinite(p).all()and (p>=0.).all()
    np.testing.assert_allclose(p.sum(-1),1.,rtol=0.,atol=1.e-6)
    return p/p.sum(-1,keepdims=True)


def predict(warm,base,p,check=False):
    pure=Engine(warm,normalize(base))
    pred=pure.decide(p)
    assert np.array_equal(pred,pure.decide(p[::-1])[::-1])
    raw={};states=[]
    for i,q in enumerate(p):
        key=sha256(q.tobytes()).hexdigest()
        if key not in raw:
            self_=Engine(warm,q)
            out=self_.decide(q[None])[0]
            trial=coefficients(self_,q)
            np.testing.assert_array_equal(out,(trial[0]+q*trial[1]).argmax(-1))
            if check and i==0:self_.validate(q,out)
            raw[key]=out
        states.append(raw[key])
    return pred,np.stack(states)


def spec():
    return dict(code=sha(Path(__file__)),seeds=list(SEEDS),seed=SEED,training=sha(SETUP),phase=CLOSE,
      forecast=sha(snapshot(SOURCE,CLOSE)),source=sha(snapshot(GROUND,CLOSE)),input=sha(old.SETUP),
      modes=list(METHODS),window=64,ops=[sha(Path(v.__file__))for v in (batch_decision,value_pairs,value_rankscope)])


def run():
    tic=monotonic();cfg_=spec()
    if SNAP.exists():
        assert read(SNAP)['spec']==cfg_
        return
    assert not(OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        f=ROOT/(t+'.npz');q=f.with_suffix('.json')
        if not q.exists():
            z,sets=panel(t);before=old.data(t,'replay')
            np.testing.assert_array_equal(z['ids'],before['ids'])
            np.testing.assert_array_equal(sets[NEGATIVE]['p'],before['p'])
            p=np.stack([normalize(obj['p'])for obj in sets.values()])
            fixed=np.stack([obj['pred']for obj in sets.values()])
            if t in informative():
                outcomes,actual=predict(before['warm'],before['p'],p,t==TASKS[0])
                np.testing.assert_equal(fixed[0],outcomes[0])
                np.testing.assert_equal(fixed[0],actual[0])
            else:outcomes=actual=fixed.copy()
            # Tied forecast clocks do not supply labels. Keep the original order of announced inputs.
            v=dict(z,p=p,arms=list(sets),fixed=fixed,outcomes=outcomes,feedback=actual)
            publish(q,dict(spec=cfg_,hash=save_npz(f,**v),n=len(sets),utc=utc()))
        assert read(q)['spec']==cfg_ and read(q)['hash']==sha(f)
        files[t]=sha(q)
        print(utc(),t,read(q)['n'],round(monotonic()-tic,1),flush=True)
    publish(SNAP,dict(spec=cfg_,files=files,utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def load(t):
    w=read(SNAP);f=ROOT/(t+'.npz');q=f.with_suffix('.json')
    assert w['spec']==spec()and sha(q)==w['files'][t]and sha(f)==read(q)['hash']
    with np.load(f,allow_pickle=False)as data_:return dict(data_)


def scores():
    tic=monotonic()
    if RESULT.exists():
        assert read(RESULT)['panel']==sha(SNAP)
        return
    table_=[];summaries=defaultdict(list)
    for t in TASKS:
        d=load(t);y=training(t)[d['ix']]
        for m in METHODS:
            for j,name in enumerate(d['arms']):
                v=d[m][j];p=d['p'][j]
                rec=metrics(d,y,v,p)
                moved=v!=d[METHODS[0]][j]
                old=d[METHODS[0]][j]==y
                subset=dict(decoder=m,arm=name,task=t,n=len(y),changed=float(moved.sum()/len(SEEDS)),
                       fixes=float((moved&(v==y)).sum()/len(SEEDS)),harms=float((moved&old).sum()/len(SEEDS)))
                table_.append(subset|rec)
                summaries[m,name].append(rec['macro_f1'])
    for name in d['arms']:
        print(name,*(round(100*np.mean(summaries[k,name]),4)for k in METHODS))
    publish(RESULT,dict(panel=sha(SNAP),table=table(RESULT.with_suffix('.csv'),table_),
                        utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':ArgumentParser().parse_args();run();scores()
