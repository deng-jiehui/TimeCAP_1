"""Conditional document effects, counterfactual search preferences and matched interventions.

No outcome access at import or during prediction. A time split, a separate fit call
and a strictly smaller set of observable columns at each step enforce the action budget.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.linalg import solve
from delta_config import OUT,HISTORY,SEEDS,read,sha,matrix
from effects import update,centered
from impact import signal,gate,combine

READERS=("literal","trust","residual","hybrid")
PLANS=("learned","proposal","open")


@lru_cache(maxsize=1)
def library_vectors():
    src=HISTORY/"features/vectors.npz"
    assert sha(src)==read(src.with_name("complete.json"))["data"]
    with np.load(src,allow_pickle=False) as z:
        return z["docs"].astype(np.float32)


def effects(z,k,vector):
    d=z["slots"]
    live=d>=0
    h=z["age"]
    assert np.array_equal(np.isfinite(h),live)
    x=vector[np.maximum(0,d)].astype(float)
    x[~live]=0.
    e=signal(z["logits"],h,k)
    assert np.all(e[~live]==0.)
    # Invalid documents cannot enter any fit or trigger. Time features enter only at a valid read.
    meta=np.stack([np.exp(-h/24.),np.exp(-h/168.)],axis=-1)
    return e,np.concatenate([x,meta*.25],axis=-1)


class Cases:
    """Columns 0..11 are alternative search results, not a jointly observed state."""
    def __init__(self,stage,t,index):
        q=matrix(stage,t,"controlled")
        d=matrix(stage,t,"impact")
        b=matrix(stage,t,"background")
        for z in (d,b):
            for key in ("ids","times"):
                np.testing.assert_array_equal(z[key],q[key])
        np.testing.assert_array_equal(q["slots"],d["slots"])
        np.testing.assert_array_equal(q["prior"],b["p"][0].mean(0))
        self.ids=q["ids"][index]
        self.p=b["p"][0][:,index].astype(float)
        self.q=q["logits"][:,index].astype(float)
        self.h=q["hidden"][:,index].astype(float)
        self.size=q["count"][index]
        self.first=q["first"][index]
        self.doc=q["slots"][index]
        self.age=d["age"][index]
        self.n,self.k=self.p.shape[1:]
        self.i=np.arange(self.n)
        self.e,self.x=effects({j:d[j][index] for j in ("age","slots","logits")},self.k,library_vectors())
        self.rule=int(read(OUT/"policy/rules"/(t+".json"))["rule"])
        self.code=np.where(self.size>=2,self.q[1].argmax(-1),0)
        for j in (1,2):
            ref=9+self.q[j,:,1:].argmax(-1)
            np.testing.assert_array_equal(self.doc[:,j],self.doc[self.i,ref])
        assert np.all(self.size>=0) and self.p.shape[0]==3

    def pair(self,a,b=-1):
        a,b,_=np.broadcast_arrays(a,b,self.i)
        c=np.column_stack([a,b]).copy()
        bad=(c<0)|(self.doc[self.i[:,None],c]<0)
        c[bad]=-1
        assert np.all((c[:,1]<0)|(c[:,0]>=0))
        return c

    def get(self,values,cols,absent=0.):
        x=values[self.i[:,None],cols].copy()
        x[cols<0]=absent
        return x

    def one_shift(self,p,columns):
        return update(p,combine(self.get(self.e,columns),columns>=0))


def gains(y,prior,q):
    return .5*(((y-prior)**2).sum(-1)-((y-q)**2).sum(-1))


def norm(a):
    return a/np.clip(np.linalg.norm(a,axis=-1,keepdims=True),1.e-9,None)


def program_features(h,q,p):
    # Only pre-action 9B states, proposed commands and the common forecast.
    return np.column_stack([norm(h),.35*softmax(q,axis=1),.5*p])


def head(h,q,p,keep,response):
    """Dual ridge on paired Brier differences. Identical observation weights for all candidate actions."""
    f=program_features(h,q,p)[keep]
    v=response[keep]
    loc=f.mean(0) if len(f) else np.zeros(f.shape[1])
    x=norm(f-loc)
    x=np.column_stack([x,np.ones(len(x))*.3])
    rms=max(float(np.sqrt(np.mean(v*v))) if len(v) else .0,.005)
    w=x.T@solve(x@x.T+4*np.eye(len(x)),v/rms,assume_a="pos") if len(x) else np.zeros((x.shape[1],v.shape[1]))
    return loc,w


def evaluate(h,q,p,loc,w):
    a=norm(program_features(h,q,p)-loc)
    return np.column_stack([a,np.ones(len(p))*.3])@w


def reliability(e,age,p):
    d=e[...,-1]-e[...,0]
    prior=p[:,-1]-p[:,0]
    fresh=np.exp(-age/24.)
    return np.stack([np.ones_like(d),np.abs(d),fresh,d*prior[:,None],
                     np.broadcast_to(1.-np.max(p,axis=1)[:,None],d.shape)],axis=2)


def fit(c,y,seed_ix):
    p=c.p[seed_ix]
    target=np.eye(c.k)[y]
    # Deduplicate repeated hits within each origin before learning a document effect.
    # A day with many alternative paths still has at most one unit of total weight.
    keep=(c.doc>=0)
    for j in range(1,c.doc.shape[1]):
        keep[:,j]&=~(c.doc[:,j,None]==c.doc[:,:j]).any(1)
    pos=np.nonzero(keep)[0]
    w=1./np.maximum(1,keep.sum(axis=1))[pos]
    x=c.x[keep]
    loc=np.average(x,axis=0,weights=w) if len(x) else np.zeros(c.x.shape[-1])
    x=x-loc
    error=target-p
    sw=np.sqrt(w)[:,None]
    # Model what is left after the forecaster, not the marginal frequency of a label in news.
    a=sw*x
    if len(a) and len(a)<x.shape[1]:
        memory=a.T@solve(a@a.T+4*np.eye(len(a)),sw*error[pos],assume_a="pos")
    else:
        memory=solve(a.T@a+4*np.eye(a.shape[1]),a.T@(sw*error[pos]),assume_a="pos")
    rate=(p.sum(0)+1.)/(len(p)+c.k)
    diff=update(p[pos],c.e[keep])-p[pos]
    feat=reliability(c.e,c.age,p)[keep]
    # Approximate Brier-optimal shrinkage of the proposed tilt, with a weak neutral prior.
    gram=(feat.T*(w*(diff**2).sum(-1)))@feat
    rhs=feat.T@(w*(diff*error[pos]).sum(-1))
    trust=solve(gram+.25*np.eye(len(rhs)),rhs+.25*np.eye(len(rhs))[0]*.5,assume_a="pos")
    first=c.one_shift(p,c.pair(0))
    proposed=c.one_shift(p,c.pair(0,np.where(c.code>0,1,-1)))
    # Four delayed outcomes at the same origin. A one-read contract commits to stopping
    # after the targeted, counter-evidence or recent search. It has no second state.
    options=[proposed]+[c.one_shift(p,c.pair(j)) for j in (6,7,8)]
    entry=np.stack([gains(target,p,x) for x in options],axis=1)
    seconds=np.stack([gains(target,first,c.one_shift(p,c.pair(0,col))) for col in (9,10,11)],axis=1)
    start=head(c.h[0],c.q[0],p,c.size>0,entry)
    follow=head(c.h[1],c.q[1],p,c.size>1,seconds)
    return dict(loc=loc,memory=memory,rate=rate,trust=trust,start_loc=start[0],start=start[1],
                next_loc=follow[0],follow=follow[1])


def first_action(c,p,params,mode):
    if mode in ("proposal","open","no_entry"):
        return (c.size>0).astype(int)
    assert mode in ("learned","no_follow")
    value=evaluate(c.h[0],c.q[0],p,params["start_loc"],params["start"])
    value[:,0]+=.08
    a=np.column_stack([np.zeros(len(p)),value]).argmax(-1)
    return np.where(c.size>0,a,0)


def next_action(c,p,params,mode,redact=False):
    j=2 if redact else 1
    logits=c.q[j]
    if mode in ("proposal","no_follow"):
        a=logits.argmax(-1)
    elif mode=="open":
        a=logits[:,1:].argmax(-1)+1
    else:
        assert mode in ("learned","no_entry")
        delta=evaluate(c.h[j],logits,p,params["next_loc"],params["follow"])
        # The second proposal is updated in action space, never using the unseen second body.
        scores=.15*softmax(logits,axis=-1)
        scores[:,1:]+=delta
        a=scores.argmax(-1)
    return np.where(c.size>1,a,0)


def actions(c,p,params,mode="learned",redact=False):
    enter=first_action(c,p,params,mode)
    more=next_action(c,p,params,mode,redact)
    first=np.array([-1,0,6,7,8])[enter]
    return c.pair(first,np.where((enter==1)&(more!=0),8+more,-1))


def reading(c,p,params,reader):
    if reader=="literal":
        return c.e
    r=np.clip(reliability(c.e,c.age,p)@params["trust"],0.,2.)
    trusted=c.e*r[...,None]
    if reader=="trust":
        return trusted
    assert reader in ("residual","hybrid")
    residual=(c.x-params["loc"])@params["memory"]
    memory=centered(np.clip(residual/params["rate"],-1.,1.))
    memory[c.doc<0]=0.
    if reader=="residual":
        return memory
    return .5*(trusted+memory)


def posterior(c,p,columns,effects,strength,rule=0):
    mask=gate(rule,c.get(c.e,columns),c.get(c.age,columns,np.inf),p)
    assert np.all((~mask)|(columns>=0))
    tilt=combine(c.get(effects,columns),mask)
    result=update(p,strength*tilt)
    assert np.isfinite(result).all() and np.all(result[~mask.any(-1)]==p[~mask.any(-1)])
    return result
