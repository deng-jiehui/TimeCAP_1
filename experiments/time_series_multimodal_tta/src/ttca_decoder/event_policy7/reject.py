"""Exploratory follow-up: learn how much to trust an intervention, including zero.

The initial 34 frozen arms and all their inference receipts remain immutable.
All inputs below are post-action attributes of the opened passages only.
"""
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.special import softmax
from study_config import RUN,SPEC,read,sha,save_npz,publish,utc,SEEDS
from effects import training,centered,update
from trajectories import load
from matched import index,volume
from check_base import receipt

LOCATION=RUN/"supplement"
NAMES=("guard","guard_auto","guard_auto_tuned","guard_raw","guard_blind",
       "guard_equal","guard_fixed","guard_first","guard_serve")
PAIRS=(("guard","discovered"),("guard","guard_auto"),("guard","guard_auto_tuned"),
       ("guard","guard_raw"),("guard","guard_blind"),("guard","guard_equal"),
       ("guard","guard_fixed"),("guard","guard_first"),("guard","main"),
       ("guard","semantic"),("guard_serve","discovered"),("guard_serve","serve"))
# Branches 0/1/2 = targeted then stop/detail/challenge. 3 = broad, 4 = decline, 5 = broad single.
STRENGTHS=(.5,1.,2.)
READERS=("literal","joint")
PROFILES=("bounded","fixed")


def language(t,state,slots,times):
    """One passage at a time: a neutral winning label is an exact abstention."""
    vectors,clock=index()
    r=load("pilot",t,"reader")
    allow=slots>=0
    k=state["evidence"].shape[-1]-1
    prob=softmax(state["evidence"].astype(float),-1)
    valid=allow&(prob.argmax(2)<k)
    age=(times[:,None]-clock[slots])[allow]/3600.
    assert np.all((age>0)&(age<=336))
    a=np.column_stack([vectors[slots[allow]],np.exp(-age/24.),np.exp(-age/(24*7.))])
    local=np.zeros_like(prob[:,:,:k])
    local[allow]=centered(np.clip(((a-r["loc"])@r["coef"])/r["rate"],-1.,1.))
    direct=centered(prob[:,:,:k])*2.
    age_weight=np.zeros_like(slots,dtype=float)
    age_weight[allow]=np.exp(-age/24.)
    left=np.array([0,0,0,3,0,3])
    right=np.array([0,1,2,4,0,3])
    l=valid[:,left]&(np.arange(6)!=4)
    r=valid[:,right]&(left!=right)
    size=l.astype(int)+r.astype(int)
    def combine(x):
        return ((x[:,left]*l[:,:,None]+x[:,right]*r[:,:,None])/np.maximum(1,size[:,:,None]))
    literal=combine(direct)
    pilot=combine(local)
    # A report can only contribute if the reader expressed directional support.
    # No publisher, task ID or score from an alternative action enters the features.
    fresh=combine(age_weight[...,None])[...,0]
    agreement=(literal*pilot).sum(-1)
    certainty=np.linalg.norm(literal,axis=-1)
    features=np.stack([np.ones_like(size),fresh,certainty,(size==2).astype(float),agreement],2)
    return dict(literal=literal,joint=(literal+pilot)/2),features,size


def trust(p,shift,features):
    # p [n,k], shift [n,alternatives,k]. The design is zero on every missing path.
    delta=update(p[:,None],shift)-p[:,None]
    support=(shift*p[:,None]).sum(-1)
    x=np.concatenate([features,support[:,:,None]],2)
    return delta,x


def fit_profile(p,y,shift,feat):
    delta,x=trust(p,shift,feat)
    # Each origin has total weight one across distinct nonzero interventions.
    valid=np.abs(delta).max(-1)>1.e-13
    for j in range(1,delta.shape[1]):
        valid[:,j]&=~(delta[:,j:j+1]==delta[:,:j]).all(2).any(1)
    w=valid/np.maximum(valid.sum(1,keepdims=True),1)
    error=np.eye(p.shape[-1])[y]-p
    mat=x.reshape(-1,x.shape[-1])
    weights=(w*(delta**2).sum(-1)).ravel()
    target=(w*(delta*error[:,None]).sum(-1)).ravel()
    # Convex Brier regression over reliability, ridge towards zero corrections.
    beta=np.linalg.solve((mat.T*weights)@mat+np.eye(x.shape[-1])*.25,mat.T@target)
    return beta,int(valid.any(1).sum())


def fit(t):
    path=LOCATION/"models"/(t+".npz")
    note=path.with_suffix(".json")
    if note.exists():
        assert read(note)["data"]==sha(path) and read(note)["code"]==sha(Path(__file__))
        return
    start=monotonic()
    z=load("policy",t,"branches")
    state=load("policy",t,"states")
    a=load("policy",t)
    np.testing.assert_array_equal(z["ids"],a["ids"])
    signals,x,size=language(t,state,z["slots"],a["times"])
    y=training(t,"policy")
    values={}
    examples={}
    for key in READERS:
        for i,strength in enumerate(STRENGTHS):
            # Only actual precommitted paths enter the training intervention bank.
            beta,n=fit_profile(z["base"],y,signals[key][:,:4]*strength,x[:,:4])
            values[key+str(i)]=beta
            examples[key+str(i)]=n
    fp=save_npz(path,**values)
    publish(note,dict(code=sha(Path(__file__)),task=t,data=fp,origins=examples,
                train=sha(RUN/"policy/branches"/(t+".json")),ridge=.25,
                seconds=monotonic()-start,utc=utc()))
    print("reliability fit",t,n,"/",len(y),flush=True)


def route_volume(slots,route):
    hits=volume(slots,route)
    return np.where(hits==0,4,np.where(hits==1,5,3))


class Safe:
    def __init__(self,t,stage):
        from batch_decision import Engine
        self.t=t
        self.stage=stage
        a=load(stage,t)
        s=load(stage,t,"states")
        z=load(stage,t,"predictions")
        with receipt(stage,t) as bg:
            self.prior=bg["discovered"]
            self.warm=bg["warm"]
            self.ids=bg["ids"]
            self.dates=bg["dates"]
        self.engine=Engine(self.warm,self.prior)
        np.testing.assert_array_equal(z["ids"],self.ids)
        np.testing.assert_array_equal(a["ids"],self.ids)
        np.testing.assert_array_equal(s["ids"],self.ids)
        self.slot=a["slots"]
        self.signals,self.x,self.size=language(t,s,self.slot,a["times"])
        self.actions=dict(zip(z["action_arms"],z["actions"],strict=True))
        self.actions["matched"]=route_volume(self.slot,self.actions["main"])
        path=LOCATION/"models"/(t+".npz")
        assert read(path.with_suffix(".json"))["data"]==sha(path)
        with np.load(path,allow_pickle=False) as model:
            self.models=dict(model)

    def posterior(self,action,reader,strength,profile):
        route=self.actions[action]
        ij=(np.arange(len(self.ids)),route)
        signal=strength*self.signals[reader][ij]
        features=self.x[ij]
        count=self.size[ij]
        delta=update(self.prior,signal)-self.prior
        if profile=="bounded":
            x=np.concatenate([features,(signal*self.prior).sum(-1,keepdims=True)],2)
            coef=self.models[reader+str(STRENGTHS.index(strength))]
            step=np.clip(x@coef,0.,1.)
        else:
            assert profile=="fixed"
            step=np.ones_like(count,dtype=float)
        step[count==0]=0.
        p=self.prior+step[...,None]*delta
        np.testing.assert_array_equal(p[count==0],self.prior[count==0])
        return p,count,step
