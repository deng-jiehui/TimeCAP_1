"""Two 9B action readouts. No backpropagation to decoder blocks or class tokens."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import os
import numpy as np
from inference import hardware
from study_config import RUN, SPEC, SEEDS, save_npz, read, sha, publish, utc
from trajectories import load
from effects import training
from check_base import receipt
from study_config import FITS,WINDOWS
from audit_fit import prefix

RANK=4
LR=0.002
STEPS=32
BETA=0.25
EDGES=((0,1),(0,2),(1,2))


def rewards(y,p):
    return -.5*np.sum((p-np.eye(p.shape[-1])[y][:,None])**2,axis=2)


def pairs(gain,mask):
    """One unit per time step. No pair for ties or absent alternatives."""
    gap=np.stack([gain[:,i]-gain[:,j] for i,j in EDGES],1)
    valid=(np.abs(gap)>1.e-12)&mask[:,None]
    row,pair=np.nonzero(valid)
    a,b=np.asarray(EDGES,dtype=int)[pair].T
    ok=gap[row,pair]>0
    w=1/np.maximum(valid.sum(1),1)[row]
    assert np.isclose(w.sum(),valid.any(1).sum())
    return row,np.where(ok,a,b),np.where(ok,b,a),w


def transform(h,loc,scale):
    x=(h.astype(float)-loc)/scale
    return np.column_stack([np.clip(x,-5.,5.),np.ones(len(x))])


def fit(x,gain,active,seed,device,prior=None):
    import torch
    torch.manual_seed(seed)
    start=monotonic()
    row,i,j,w=pairs(gain,active)
    n=len(set(row))
    if prior is not None:
        loc,scale=prior["loc"],prior["scale"]
    elif n:
        loc=x[np.unique(row)].astype(float).mean(0)
        scale=np.sqrt(np.mean((x[np.unique(row)].astype(float)-loc)**2,axis=0)+1.e-4)
    else:
        loc=np.zeros(x.shape[-1])
        scale=np.ones_like(loc)
    pack=lambda x:torch.as_tensor(x,device=device,dtype=torch.float32)
    h=pack(transform(x,loc,scale))
    u=(torch.randn(h.shape[1],RANK,device=device)*.004).requires_grad_()
    v=torch.zeros((RANK,3),device=device,requires_grad=True)
    if prior is not None:
        u=pack(prior["u"]).detach().clone().requires_grad_()
        v=pack(prior["v"]).detach().clone().requires_grad_()
    hist=[]
    if n:
        r,a,b=[torch.as_tensor(x,device=device,dtype=torch.long) for x in (row,i,j)]
        weight=pack(w)
        opt=torch.optim.AdamW([u,v],lr=LR,weight_decay=.01)
        valid=torch.as_tensor(active,device=device,dtype=torch.bool)
        for _ in range(STEPS):
            # log pi_theta(a)/pi_ref(a) - log pi_theta(b)/pi_ref(b)
            # equals delta_a - delta_b by cancellation of log normalizers.
            delta=h@u@v
            ll=torch.nn.functional.logsigmoid(BETA*(delta[r,a]-delta[r,b]))
            loss=-(weight*ll).sum()/weight.sum()+.0005*delta[valid].square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            hist.append(float(loss.detach()))
        assert np.isfinite(hist).all()
    return dict(loc=loc,scale=scale,u=u.detach().cpu().numpy(),v=v.detach().cpu().numpy()),dict(
           seed=seed,origins=n,pairs=len(row),loss=hist,seconds=monotonic()-start)


def change(h,model,prefix):
    x=transform(h,model[prefix+"loc"],model[prefix+"scale"])
    return (x@model[prefix+"u"])@model[prefix+"v"]


def decisions(states,paths,model,multiplier,blind=False):
    origin=1 if blind else 0
    first=states["reference"][2].astype(float)
    follow=states["reference"][origin].astype(float)
    all_first,all_follow=[],[]
    for seed in SEEDS:
        df=change(states["hidden"][2],model,f"entry_{seed}_")
        dv=change(states["hidden"][origin],model,f"next_{seed}_")
        a=np.argmax(first+multiplier*df,axis=1)
        b=np.argmax(follow+multiplier*dv,axis=1)
        a[paths["count"]==0]=0
        b[~states["eligible"]]=0
        all_first.append(a)
        all_follow.append(b)
    return np.stack(all_first),np.stack(all_follow)


def learn(obs,paths,z,y,continuation,device,previous=None):
    n=len(y)
    trace={"entry":[],"next":[]}
    learned={}
    for j,seed in enumerate(SEEDS):
        # Decisions only depend on a previous, already released version.
        p0=np.stack([z["base"][:n],z["prob"][np.arange(n),continuation[j,:n]],z["prob"][:n,3]],1)
        for key,idx,prob,mask in (("entry",2,p0,paths["count"]>0),
                                    ("next",0,z["prob"][:n,:3],obs["eligible"])):
            start=None
            stem=f"{key}_{seed}_"
            if previous is not None and np.any(previous[stem+"v"]):
                start={a:previous[stem+a] for a in ("u","v","loc","scale")}
            m,info=fit(obs["hidden"][idx,:n],rewards(y,prob),mask[:n],seed,device,prior=start)
            trace[key].append(info)
            for param,value in m.items():
                learned[stem+param]=value
    return learned,trace


def build(t,device,hw):
    start=monotonic()
    p=RUN/"policy/heads"/(t+".npz")
    if p.with_suffix(".json").exists():
        load("policy",t,"heads")
        return
    obs=load("policy",t,"states")
    paths=load("policy",t)
    z=load("policy",t,"branches")
    np.testing.assert_array_equal(obs["ids"],z["ids"])
    np.testing.assert_array_equal(paths["ids"],z["ids"])
    n=len(z["ids"])
    cut=n*3//5
    split=cut+1
    with receipt("policy",t) as old,receipt("cal",t) as cal:
        last=int(max(old["reveal"]))
        reveal=int(old["reveal"][cut-1])
        assert reveal<old["times"][split] and last<cal["times"][0]
    parents={kind:sha(RUN/"policy"/kind/(t+".json")) for kind in ("paths","states","branches")}
    common=dict(inputs=parents,rank=RANK,learning_rate=LR,steps=STEPS,beta=BETA,
                hardware=hw,code=sha(Path(__file__)))
    ref=np.tile(obs["reference"][0].argmax(1),(len(SEEDS),1))
    early=RUN/"policy/early_heads"/(t+".npz")
    if not early.with_suffix(".json").exists():
        lo=FITS[t]["policy_start"]
        path=WINDOWS/"encoder"/(t+".npz")
        labels=prefix(path,"train_y",lo+cut).ravel().astype(int)[lo:]
        np.testing.assert_array_equal(prefix(path,"ids",lo+cut).ravel()[lo:],z["ids"][:cut])
        v1,trace=learn(obs,paths,z,labels,ref,device)
        e,f=decisions(obs,paths,v1,1.)
        routes=np.where(e==1,f,np.where(e==2,3,4))
        all_p=np.concatenate([z["prob"],z["base"][:,None]],axis=1)
        chosen=all_p[np.arange(n),routes]
        saved=save_npz(early,**v1,issued=z["ids"][split:],entry=e[:,split:],follow=f[:,split:],
                        before=chosen[:,split:],paths=routes[:,split:])
        publish(early.with_suffix(".json"),dict(data=saved,n=cut,held=n-split,trace=trace,
                  last_release=reveal,seconds=monotonic()-start,utc=utc(),**common))
    # The held trajectory is sealed before its target can be used for the next update.
    v1=load("policy",t,"early_heads")
    np.testing.assert_array_equal(v1["issued"],z["ids"][split:])
    ref[:,split:]=v1["follow"]
    y=training(t,"policy")
    v2,trace=learn(obs,paths,z,y,ref,device,previous=v1)
    truth=np.eye(z["base"].shape[-1])[y[split:]]
    loss=lambda p:.5*np.square(p-truth).sum(-1)
    advantage=loss(z["base"][split:])-loss(v1["before"])
    fp=save_npz(p,**v2)
    publish(p.with_suffix(".json"),dict(data=fp,trace=trace,last_release=last,n=n,
                warm_start=sha(early.with_suffix(".json")),held_brier_gain=advantage.mean(1).tolist(),
                seconds=monotonic()-start,utc=utc(),**common))
    print(t,"entry / follow",*[trace[j][0]["origins"] for j in ("entry","next")],
          "held after first update",n-split,round(float(advantage.mean()),6),flush=True)


def main(physical):
    todo=[t for t in SPEC if not (RUN/"policy/heads"/(t+".json")).exists()]
    if not todo:
        return
    assert all((RUN/"policy/branches"/(t+".json")).exists() for t in SPEC)
    hw=hardware(physical)
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==hw["name"]
    uid=getattr(torch.cuda.get_device_properties(0),"uuid",None)
    assert not uid or str(uid).removeprefix("GPU-")==hw["uuid"].removeprefix("GPU-")
    print(utc(),"verified before fitting",hw,flush=True)
    for t in todo:
        build(t,"cuda:0",hw)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--physical",type=int,choices=(0,1),required=True)
    main(ap.parse_args().physical)
