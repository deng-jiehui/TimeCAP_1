"""Use only previous, actually observed forecast pairs to put an updated score on its original scale."""
from value_bridge import (STAGES,TRIAL as OLD,SEED,np,Path,sha,OUT,TASKS,SEEDS,ArgumentParser,
              strict,posterior,freeze,review_calibration,result,mark,absent,pick,POLICIES,PREVIOUS)
from value_analogue import source_free,BASE

BOUND=63
TRIAL='stability'
# The context is the same 63 previous decisions used by the existing 64-step decision rule.
BUILD=('transport','variance','location','raw')
EPS=1.e-10


def mapping(p,q,accepted,clock,method):
    assert p.shape==q.shape and len(clock)==len(q)and (np.diff(clock)>=0).all()
    assert accepted.shape==clock.shape
    if method=='raw':return q
    y=q.copy()
    # Fix the reference sample strictly before the first simultaneous decision. No outcome labels,
    # no comparison policy's passages, no measurements on unanswered requests.
    end=np.searchsorted(clock,clock,side='left')
    k=q.shape[-1]
    for i in np.flatnonzero(accepted):
        hi=end[i];lo=max(0,hi-BOUND)
        j=lo+np.flatnonzero(accepted[lo:hi])
        if not len(j) or np.array_equal(p[i],q[i]):continue
        assert clock[j].max()<clock[i]
        a,b=p[j],q[j]
        if method=='transport':
            # Sort separately. Equal predicted levels use the midpoint of tied ranks.
            new=np.empty(k)
            for c in range(k):
                x=np.sort(b[:,c])
                v=np.sort(a[:,c])
                values,start,sizes=np.unique(x,return_index=True,return_counts=True)
                observed=np.add.reduceat(v,start)/sizes
                # Preserve distance beyond the empirical support where possible.
                new[c]=np.interp(q[i,c],values,observed)+min(0.,q[i,c]-x[0])+max(0.,q[i,c]-x[-1])
        elif method=='variance':
            std=b.std(0)
            slope=np.divide(a.std(0),std,out=np.ones_like(std),where=std>EPS)
            new=a.mean(0)+(q[i]-b.mean(0))*slope
        elif method=='location':new=q[i]+(a-b).mean(0)
        else:raise KeyError(method)
        blend=len(j)/(len(j)+8.)
        v=np.maximum(0.,q[i]+blend*(new-q[i]))
        if v.sum()>EPS:y[i]=v/v.sum()
    return y


def adjust(z,trial,method):
    active=trial['step']>0.
    scores=np.stack([mapping(p,q,ok,z['times'],method)for p,q,ok in zip(z['p'],trial['p'],active,strict=True)])
    out=dict(trial,p=scores,pred=posterior(z,scores))
    strict(z,out)
    return out


def cases(t,stage):
    z=source_free(t,stage,BASE)
    d=result(PREVIOUS,t,stage)
    assert list(d['ids'])==list(z['ids'])
    out=dict(routine=absent(z))
    for policy in (*POLICIES,'blind_expert','blind_robot','expert_blind',
                   'expert_clock_robot','expert_clock_target','expert_clock_free',
                   'expert_words_automatic','expert_words_heading','expert_words_probe','expert_words_ask',
                   'expert_all','expert_forced','expert_hold','shuffle_expert','shuffle_robot',
                   'expert_same','expert_previous'):
        record=pick(d,policy)
        for method in BUILD:
            out[policy+'_'+method]=adjust(z,record,method)
    return out


def run(stage):
    cfg=dict(seed=SEED,span=BOUND,previous=sha(mark(PREVIOUS,stage)),program=sha(Path(__file__)))
    freeze(TRIAL,stage,cfg,cases,restrict=False)
    if stage=='cal':review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=STAGES)
    run(p.parse_args().stage)
