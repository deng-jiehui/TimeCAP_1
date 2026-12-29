"""One reader intervention. Retain the old learned direction only within the report's own support."""
import numpy as np
from scipy.special import softmax
from effects import update

DECAY_HOURS=48.   # inherited from event_delta7/impact.signal
ABSENT,UNRELATED,AMBIGUOUS,CONTRADICTED,ACCEPTED=range(5)


def projection(logits,age,legacy):
    """Project one set of already acquired reports. Never inspect alternative search results.

    A/B: lower/higher outcome. C: two tails for three classes, abstention for two.
    D: no useful link. Use the model's top-two probability gap as a score, not a
    calibrated correctness probability. All directions have log-odds span one.
    """
    assert legacy.ndim==3 and legacy.shape[:2]==age.shape==logits.shape[:2]
    k=legacy.shape[-1]
    assert k in (2,3) and logits.shape[-1]==4
    assert np.isfinite(legacy).all() and np.isfinite(logits).all()
    assert np.all(((age>0)&(age<=336))|np.isposinf(age))
    visible=np.isfinite(age)
    prob=softmax(logits.astype(float),axis=-1)
    choice=prob.argmax(-1)
    ordered=np.sort(prob,axis=-1)
    gap=ordered[...,-1]-ordered[...,-2]
    axis=np.linspace(-.5,.5,k)
    tails=np.array([1.,-2.,1.])/3. if k==3 else np.zeros(k)
    basis=np.stack([-axis,axis,tails,np.zeros(k)])[choice]
    direct=(basis**2).sum(-1)
    support=visible&(direct>0)&(gap>0)
    value=np.divide((basis*legacy).sum(-1),direct,out=np.zeros_like(gap),where=support)
    cap=np.where(support,gap*np.exp(-age/DECAY_HOURS),0.)
    strength=np.clip(value,0.,cap)
    reason=np.where(~visible,ABSENT,np.where(choice==3,UNRELATED,np.where(~support,AMBIGUOUS,
             np.where(strength>0,ACCEPTED,CONTRADICTED))))
    # A rejected article neither moves the first result nor changes its normalization.
    keep=reason==ACCEPTED
    delta=(strength[...,None]*basis).sum(1)/np.maximum(1,keep.sum(1))[:,None]
    assert np.all(np.ptp(delta,axis=-1)<=cap.max(1)+1e-12)
    return dict(delta=delta,reason=reason,margin=gap,choice=np.where(visible,choice,-1),cap=cap,
                value=value,strength=strength)


def apply(prior,logits,age,legacy):
    info=projection(logits,age,legacy)
    delta=info["delta"]
    post=update(prior,delta)
    noop=np.all(delta==0.,axis=-1)
    np.testing.assert_array_equal(post[noop],prior[noop])
    np.testing.assert_allclose(post.sum(-1),1.,atol=1.e-10,rtol=0.)
    assert np.all(prior>0) and np.all(post>0)
    change=np.log(post/prior)
    assert np.all(np.ptp(change,axis=1)<=info["cap"].max(1)+1.e-9)
    return post,info
