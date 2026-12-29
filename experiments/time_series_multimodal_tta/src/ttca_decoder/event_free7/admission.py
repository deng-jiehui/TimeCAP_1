"""Mechanism fixed before review. No document or task specific fitted parameters."""
import numpy as np
from scipy.special import softmax

# Carry over the 48-hour margin cap of event_gate7, without its residual direction learner.
DECAY=48.
COMPATIBLE=("admit","no_evidence","past_only","tie","missing","weaker_repeat")
GRID=(0.,.25,.5,1.)


def strength(logits,classes,hours,past):
    assert classes in (2,3) and np.isfinite(logits).all()
    assert 0<hours<=336
    p=softmax(np.asarray(logits,dtype=np.float64)[:classes+1])
    label=int(np.argmax(p))
    gap=float(np.sort(p)[-1]-np.sort(p)[-2])
    if past:
        reason="past_only"
    elif gap==0:
        reason="tie"
    elif label==classes:
        reason="no_evidence"
    else:
        reason="admit"
    return reason,label,gap,float(gap*np.exp(-hours/DECAY)) if reason=="admit" else 0.


def step(k,observations):
    # A repetition cannot stack the same direction. Competing evidence cancels in log odds.
    delta=np.zeros(k,dtype=float)
    reasons=[]
    best={}
    for i,obs in enumerate(observations):
        if obs is None:
            reasons.append("missing")
            continue
        why,label,_,v=obs
        reasons.append(why)
        if why=="admit":
            if v<=delta[label]:
                reasons[i]="weaker_repeat"
            else:
                if label in best:
                    reasons[best[label]]="weaker_repeat"
                best[label]=i
                delta[label]=v
    assert np.ptp(delta)<=1. and set(reasons)<=set(COMPATIBLE)
    return delta,reasons


def revise(p,off,slope,gain,scale):
    assert p.ndim==3 and gain.shape==p.shape[1:]
    assert scale in GRID and np.isfinite(p).all() and np.all(p>0)
    q=p.copy()
    mask=(np.ptp(gain,axis=-1)>0)&(scale!=0.)
    if mask.any():
        q[:,mask]=softmax(np.log(p[:,mask])+scale*gain[None,mask],axis=-1)
    np.testing.assert_array_equal(p[:,~mask],q[:,~mask])
    np.testing.assert_allclose(q.sum(-1),1.,atol=1.e-10,rtol=0.)
    assert np.all(np.ptp(np.log(q/p),axis=-1)<=scale+1e-9)
    pred=(off+slope*q).argmax(-1)
    return q,pred
