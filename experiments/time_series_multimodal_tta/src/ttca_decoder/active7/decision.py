"""Use identical simulated outcomes for every proposed revision and the reference."""
import numpy as np


def scores(actual,assigned,hits):
    return (2.*hits/np.maximum(1,actual+assigned)).mean(-1)


def compare(actual,hist,correct,base_hist,base_correct,ref,p):
    """For each candidate class, integrate the current label exactly, conditional on past draws."""
    k=len(p)
    eye=np.eye(k,dtype=int)
    a=actual[:,None,:]+eye[None,:,:]
    base=scores(a,base_hist+eye[ref],base_correct[:,None,:]+eye*eye[ref])
    gain=[]; loss=[]
    for j in range(k):
        change=scores(a,hist+eye[j],correct[:,None,:]+eye*eye[j])-base
        gain.append(change.mean(0)@p)
        loss.append((change < -1.e-12).mean(0)@p)
    return np.asarray(gain),np.asarray(loss)


def guarded(p,ref,warm,cfg,seed,unconstrained=False):
    """The recent prefix is revisited only through past forecasts. No realized label feedback.
    A fallback keeps the reference *today*, and does not undo earlier errors.
    """
    n,k=p.shape
    h=min(cfg.history-1,len(warm))
    z=np.vstack([warm[len(warm)-h:],p])
    reference=np.r_[z[:h].argmax(1),ref]
    assert len(reference)==len(z) and np.allclose(z.sum(1),1.)
    decisions=reference.copy()
    rng=np.random.default_rng(seed)
    # Time is the first dimension. Appending future rows cannot change any earlier draw.
    uniforms=rng.random((len(z),cfg.worlds))
    y=(uniforms[:,:,None]>z.cumsum(1)[:,None,:-1]).sum(2)
    eye=np.eye(k,dtype=int)
    def past(i,actions):
        return eye[actions[i]],(y[i,:,None]==actions[i])*eye[actions[i]]
    count=np.zeros((cfg.worlds,k),int)
    hits=np.zeros_like(count);protected=np.zeros_like(count)
    chosen=np.zeros(k,int);base=np.zeros_like(chosen)
    trace=[]
    for i,prob in enumerate(z):
        if i>=h:
            r=reference[i]
            gains,risk=compare(count,chosen,hits,base,protected,r,prob)
            eligible=(risk<=cfg.alpha)&(gains>=-1.e-12)
            if unconstrained:eligible[:]=True
            if eligible.any():
                best=np.where(eligible,gains,-np.inf).max()
                act=r if eligible[r] and gains[r]>=best-1e-12 else int(np.where(eligible,gains,-np.inf).argmax())
            else:act=r
            decisions[i]=act
            trace.append([act,r,prob.argmax(),gains[act],risk[act],int(not eligible.any()),*gains,*risk])
        for j,direction in ((i,1),(i-cfg.history+1,-1)):
            if j<0:continue
            count+=direction*eye[y[j]]
            h1,x=past(j,decisions);h2,v=past(j,reference)
            chosen+=direction*h1;hits+=direction*x
            base+=direction*h2;protected+=direction*v
    return decisions[h:],np.array(trace)


def rolling(p,warm,history):
    """Same iterative soft-count rule as mass_model.policy, with all unscored warm-up rows."""
    if p.shape[1]==2:return p.argmax(1)
    h=min(history,len(warm))
    assert h>0
    x=np.vstack([warm[-h:],p])
    ref=x[h+np.arange(len(p))[:,None]-1-np.arange(h)[None,:]]
    pi=ref.mean(1);mass=pi.copy();hit=(ref*ref).mean(1)
    eye=np.eye(p.shape[-1])
    for j in range(64):
        z=(pi+mass).clip(1e-9)
        o=eye[((ref-hit[:,None,:]/z[:,None,:])/z[:,None,:]).argmax(2)]
        mass+=(o.mean(1)-mass)*(2./(j+2))
        hit+=((ref*o).mean(1)-hit)*(2./(j+2))
    z=(pi+mass).clip(1e-9)
    return ((p-hit/z)/z).argmax(1)
