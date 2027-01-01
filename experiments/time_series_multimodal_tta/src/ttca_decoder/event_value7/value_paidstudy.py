"""Calibrate a policy which may update from its own previous searches. All other receipts are hidden."""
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
from value_actionloss import apply as current,returns,measure
from value_topicviews import (CROWD,DESK,DIGITS,PLAIN,HEADER_ONLY,FIND,ISSUE,ALL,
     mark as searched,load as topics,press,open_terms,USUAL)
from value_purchases import (KERNEL,ENOUGH,EQUALIZATION,weights,paired,post_value,
    plans as priced,act,schedule as policy,historical_age,AUTO,DYNAMIC,RAW,WRITTEN,COLD,FREE)
from value_releaseunit import share
from value_firmness import origin,PRIMARY,PRIOR
from value_offerdesk import best,match
from value_invoice import TRIAL as BILL
import value_actionloss,value_purchases,value_topicviews,value_releaseunit,value_invoice
from value_gatesample import TRIAL as COMPRESSED
from value_reachability import read_ as bound,seal as limits
from value_paidgate import AGENT as ISSUED,ENDOGENOUS,prospective,mask
from value_purchases import BETTER,POST,SEPARATE
import value_gatesample,value_paidgate,value_reachability
from value_paidstream import (HOME,DAYS,ORDER,STATIC,CHOICES,READ,CONDITIONAL,POOLED,BLIND,FORCE,ACCEPT,
    FULL,ENDOG,AUTO_MATCH,LANG,LITERAL,UNWRITTEN,VALID,OPERATORS,INFO,FROZEN,segment,slices,
    old_rows,ledger,paid,roll,initial,extended,select,spend,history_end,meta_hash,saved,execute)
import value_paidstream

TRIAL='paidstudy'
BLANK='hidden'
TIME='recency'
PAST='earlier'
HISTORICAL='frozen'
NO_MORE='stop'


def masks(z,h,r,book,t):
    a=r['request'][0]
    asked=a>=0;seen=r['observed'][0]
    use=book['taken']
    n=len(a)
    if not asked.any():return {k:absent(z)for k in (BLANK,TIME,PAST)}
    age=historical_age(t,h,z)
    outputs={}
    for name,d in [(BLANK,np.zeros_like(age)),(TIME,age),(PAST,h['delayed'])]:
        change=np.where(use[:,None],d[np.arange(n),a],0.)
        outputs[name]=delivery(z,a,asked,seen,change)
        np.testing.assert_array_equal(outputs[name]['observed'],r['observed'])
    np.testing.assert_array_equal(outputs[BLANK]['p'],z['p'])
    return outputs


def suite(t,s):
    z=origin(t,s,PRIMARY);h=current(t,s,z);legal=bound(t,s,PRIMARY)
    old=result(COMPRESSED,t,s)
    out={k:pick(old,k)for k in (PRIOR,PRIMARY,ISSUED,'numbers_reach','pooled_reach')}
    out[HISTORICAL]=pick(result(OLDER,t,s),'strict_agent')
    out[NO_MORE]=absent(z)
    for rule in OPERATORS:
        req=out[ORDER]['request'][0]if rule==AUTO_MATCH else None
        v,a,_=execute(t,s,z,h,legal,rule,req)
        out[rule]=v
        if rule==ORDER:
            out.update(masks(z,h,v,a,t))
            if s==CLOSE:
                # It must exactly reproduce the static baseline until feedback first becomes available.
                for k,x in v.items():
                    w=a['rated']==0
                    np.testing.assert_allclose(x[:,w],out[ISSUED][k][:,w],atol=1.e-12,rtol=0.)
    np.testing.assert_array_equal(out[ORDER]['asked'],out[AUTO_MATCH]['asked'])
    for j,u in zip(out[ORDER]['request'][0],out[AUTO_MATCH]['request'][0],strict=True):
        if j>=0:assert h['keys'][j]['channel']==h['keys'][u]['channel']
    return out


def parameters(s):
    return dict(software=sha(Path(__file__)),instructions=sha(Path(value_paidstream.__file__)),stage=s,
        seed=SEED,seeds=list(SEEDS),updates=DAYS,replay=sha(snapshot(COMPRESSED,s)),
        base=sha(snapshot(OLDER,s)),caps=sha(limits(s,PRIMARY)),proposals=sha(searched(s)),
        practice=sha(payoff()),policies=list(OPERATORS),period=s)


def tally(t,s):
    fixed=result(COMPRESSED,t,s);anchor=pick(fixed,ISSUED)
    for rule in OPERATORS:
        a,b,q=saved(t,s,rule)
        use=b['act']>=0;used=b['taken'];hit=b['answered']
        assert not (used&~hit).any()and not (hit&~use).any()
        assert np.all(b['last']<b['times'])
        assert np.array_equal(hit,a['observed'][0])
        delta=(a['pred']!=anchor['pred']).any(0)
        yield dict(task=t,rule=rule,n=len(use),updated=int((b['rated']>0).sum()),skip=int((~use).sum()),
            no_reply=int((use&~hit).sum()),declined=int((hit&~used).sum()),used=int(used.sum()),
            feedback=len(q['prob']),cost=int(b['fee'].sum()),different_order=int((b['act']!=anchor['request'][0]).sum()),
            different_decision=int(delta.sum()),through=int(b['through'][0]))


def run(s):
    freeze(TRIAL,s,parameters(s),suite,False)
    d=HOME/s/'complete.json'
    cfg=dict(spec=parameters(s),forecast=sha(snapshot(TRIAL,s)),
        files={t:{label:sha(history_end(t,s,label))for label in OPERATORS}for t in TASKS})
    if not d.exists():
        summary=[a for t in TASKS for a in tally(t,s)]
        publish(d,dict(cfg=cfg,table=table(d.with_suffix('.csv'),summary)))
    else:assert read(d)['cfg']==cfg
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)
