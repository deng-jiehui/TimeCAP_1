"""Safe revision of one pending decision. No observed future class enters the comparison."""
import numpy as np
from decision import scores


def marginal(actual,assigned,hits,reference,p,raw=False):
    """Exactly integrate the current outcome for each paired history.

    Every comparison shares the same realized action history. The risk statistic is
    the fraction of histories on which the conditional *expected* gain is negative.
    This is distinct from a guarantee on the realized F1 of a new test sequence.
    """
    k=len(p)
    eye=np.eye(k,dtype=int)
    count=actual[:,None,:]+eye[None,:,:]
    def results(choice):
        return scores(count,assigned+eye[choice],hits[:,None,:]+eye*eye[choice])
    base=results(reference)
    gain,loss,conditional=[],[],[]
    for j in range(k):
        change=results(j)-base
        expected=change@p
        gain.append(expected.mean())
        loss.append((change < -1.e-12).mean(0)@p)
        conditional.append((expected < -1.e-12).mean())
    return np.array(gain),np.array(loss if raw else conditional),np.array(loss)


def revision(p,reference,warm,cfg,seed=2026,mode='conditional'):
    """A 64-position trailing simulator. It never reads future forecasts or labels."""
    assert mode in ('conditional','unconstrained','realized')
    n,k=p.shape
    h=min(cfg.history-1,len(warm))
    ps=np.vstack([warm[len(warm)-h:],p])
    ref=np.r_[ps[:h].argmax(1),reference]
    assert len(ps)==len(ref) and np.allclose(ps.sum(1),1.) and (ps>=0).all()
    action=ref.copy()
    rng=np.random.default_rng(seed)
    u=rng.random((len(ps),cfg.worlds))
    outcomes=(u[:,:,None]>ps[:,None,:-1].cumsum(2)).sum(2)
    eye=np.eye(k,dtype=int)
    hits=np.zeros((cfg.worlds,k),int)
    count=np.zeros_like(hits)
    assigned=np.zeros(k,int)
    trace=[]
    for i,prob in enumerate(ps):
        if i>=h:
            r=ref[i]
            g,risk,raw=marginal(count,assigned,hits,r,prob,raw=(mode=='realized'))
            ok=(g>=-1.e-12)&(risk<=cfg.alpha)
            assert ok[r] and g[r]==0 and risk[r]==0
            if mode=='unconstrained':
                ok[:]=True
            best=int(np.where(ok,g,-np.inf).argmax())
            act=best if g[best]>1.e-12 else int(r)
            action[i]=act
            trace.append([act,r,prob.argmax(),g[act],risk[act],raw[act],g.argmax(),*g,*risk,*raw])
        # The next forecast sees no more than history-1 previous draws, all unlabelled.
        for j,direction in ((i,1),(i-cfg.history+1,-1)):
            if j<0:
                continue
            choice=action[j]
            count+=direction*eye[outcomes[j]]
            hits[:,choice]+=direction*(outcomes[j]==choice)
            assigned[choice]+=direction
    return action[h:],np.array(trace)
