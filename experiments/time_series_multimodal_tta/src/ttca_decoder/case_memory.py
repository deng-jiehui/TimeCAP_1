"""Train a causal metric on historical forecast errors and read them at today's level."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from types import SimpleNamespace
import ground_baseline as gb
import ground_data as gd
from delay_api import SOURCE
from features import scaled
from eventllm_numeric import vector

PARAM=dict(dim=16,lr=.002,epochs=32,topk=32,weight_decay=.02,batch="full",optimizer="AdamW",
           min_history=16,prior_count=1,metric_temperature=1.,seed_split=2026)
VARIANTS=("cases","old_events","no_events","stale","no_encoder","raw_labels","cosine","no_metric",
          "no_anchor","only_anchor","top5","all_cases","contrast")


def views(d,rows,ev):
    """Same cue budget for the retrieved and linear branches, with a physical anchor."""
    x=d.x
    raw=np.array([vector(d.ds,r["evidence"]) for r in rows],float)
    aux=ev["x"].astype(float)
    past=x[:,-1]

    tr=d.tr
    y=d.y[tr]
    if d.group=="weather":
        current=ev["mos"]
        extra=np.c_[current,ev["change"],aux[:,[0,1,2,3,4,5,7,9,10,11,12,17,30,31,34,36]]]
        orig=np.c_[raw[:,:4].max(1),raw[:,:4].mean(1),raw[:,4:].max(1)]
        new=np.c_[current[:,4:7],aux[:,[0,9]]]
        compact=np.c_[past[:,0],x[:,-6:,0].mean(1),past[:,1]-x[:,-6,1],past[:,2]]
        pivot=np.zeros(d.n)
        actual=y.astype(float)
    elif d.group=="finance":
        index=0 if d.ds.endswith("500") else 2
        r=(x[:,1:]/x[:,:-1]-1)*100
        moves=r[:,-1]
        hist=r[:,:,index]
        vix=past[:,1]
        compact=np.c_[moves[:,0],moves[:,1],moves[:,2],moves[:,3],moves[:,7],vix,
                      hist[:,-5:].std(1),hist.std(1)]
        orig=raw
        # Foreign close precedes the NY ETF session. Use its change since the Japanese close.
        if index==2:
            pivot=aux[:,0].copy()
            new=np.c_[pivot,aux[:,[1,2,3,8]]]
        else:
            pivot=np.zeros(d.n)
            new=np.c_[aux[:,0],aux[:,[3,6,9]]]
        extra=aux
        actual=(x[tr+1,-1,index]/past[tr,index]-1)*100
        np.testing.assert_array_equal(np.digitize(actual,[-1,1]),y)
    else:
        threshold=6.26 if d.ds.endswith("positive") else 7.84
        pivot=past[:,3]-threshold
        actual=x[tr+1,-1,3]-threshold
        np.testing.assert_array_equal((actual>0).astype(int),y)
        compact=np.c_[pivot,past[:,3]-x[:,-2,3],past[:,3]-x[:,-4,3],np.sign(pivot)]
        extra=aux
        orig=raw
        new=aux[:,:3]
    assert np.all(tr+1<d.cal[0])
    assert np.isfinite(extra).all()
    def scale(z):
        return scaled(z,tr)
    return dict(compact=scale(compact),old=scale(orig),new=scale(new),extra=scale(extra),
                pivot=pivot,actual=actual)


@torch.no_grad()
def encoder(d,text,seed,device,saved,meta):
    folder=SOURCE/"models"/d.ds
    i=gd.SEEDS.index(seed)
    torch.manual_seed(seed)
    x=torch.tensor(d.x,dtype=torch.float32,device=device)
    s=torch.tensor(text,device=device)
    cfg=SimpleNamespace(**gb.CONFIG,seq_len=x.size(1),enc_in=x.size(2),num_class=d.k)
    f=folder/"event"/f"card_seed-{seed}.pt"
    assert gd.sha(f)==meta["logs"]["event"][i]["weights"]
    state=torch.load(f,map_location=device,weights_only=True)
    net=gb.Model(cfg,device,patch_len=16,stride=8).to(device)
    net.load_state_dict(state["model"])
    net.eval()
    z,h=zip(*(net(u,v) for u,v in zip(x.split(128),s.split(128),strict=True)))
    h=F.normalize(torch.cat(h),dim=1)
    top=d.tr[torch.argsort(-(h[d.qs]@h[d.tr].T),dim=1,stable=True)[:,:5].cpu().numpy()]
    np.testing.assert_array_equal(top,saved["refs_event"][i])
    np.testing.assert_allclose(torch.cat(z)[d.qs].cpu().numpy(),saved["event"][i],atol=1e-6)
    return h


def transfer(group,actual,pivot,tr,query):
    value=actual[None,:]-pivot[tr][None,:]+pivot[query,None]
    if group=="finance":
        return (value>=-1).long()+(value>=1).long()
    return (value>0).long()


def distance(x,idx,tr):
    # Per-view mean square distance. Avoid cdist's nondeterministic CUDA backward.
    a,b=x[idx],x[tr]
    return (a.square().sum(1,keepdim=True)+b.square().sum(1)[None]-2*a@b.T).clamp_min(0)/x.size(1)


class Metric(nn.Module):
    def __init__(self,h,c):
        super().__init__()
        self.key=nn.Linear(h+c,PARAM["dim"],bias=False)
        self.context=nn.Linear(c,PARAM["dim"])
        self.relevance=nn.Parameter(torch.zeros(4))

    def forward(self,h,ctx,fixed,idx,tr):
        z=self.key(torch.cat([h,ctx],1))*torch.sigmoid(self.context(ctx))
        pairs=torch.stack([*fixed,distance(z,idx,tr)])
        return -(pairs*self.relevance.exp()[:,None,None]).sum(0)


def read(sim,labels,k,topk):
    selected=torch.argsort(sim,descending=True,stable=True)[:,:topk]
    score=sim.gather(1,selected)
    target=labels.gather(1,selected)
    w=score.softmax(1)
    p=(w[:,:,None]*F.one_hot(target,k)).sum(1)
    return (p*topk+1/k)/(topk+1),selected,w


class History:
    def __init__(self,d,v,h,device):
        self.d=d
        self.dev=device
        self.h=h
        self.tr=torch.tensor(d.tr,device=device)
        self.q=torch.tensor(d.qs,device=device)
        self.ix=self.tr[PARAM["min_history"]+(2 if d.group=="weather" else 21):]
        self.causal=torch.tensor(d.ready[d.tr][None,:]<d.start[self.ix.cpu().numpy(),None],device=device)
        assert int(self.causal.sum(1).min())>=PARAM["min_history"]
        self.views={a:torch.as_tensor(b,device=device,dtype=torch.float32) for a,b in v.items()}
        self.views["actual"]=torch.tensor(v["actual"],device=device,dtype=torch.float64)
        self.views["pivot"]=torch.tensor(v["pivot"],device=device,dtype=torch.float64)
        self.y=torch.tensor(d.y[d.tr],device=device)
        assert torch.equal(self.tr,torch.arange(len(self.y),device=device))
        u=h[self.tr]
        self.shape=((h-u.mean(0))/u.std(0).clamp_min(1e-4)).clamp(-4,4)

    def context(self,arm):
        d=self.d
        old,new,c,p=[self.views[k] for k in ("old","new","compact","pivot")]
        if arm=="no_events":
            old=torch.zeros_like(old)
        if arm in ("old_events","no_events"):
            new=torch.zeros_like(new)
            if d.group=="finance":
                p=torch.zeros_like(p)
        if arm=="stale":
            ix=(torch.arange(len(p),device=self.dev)-7).clamp_min(0)
            old,new=old[ix],new[ix]
            if d.group=="finance":
                p=p[ix]
        if arm in ("no_anchor","raw_labels"):
            p=torch.zeros_like(p)
        if d.group=="finance" and d.ds.endswith("nikkei"):
            anchor=torch.stack([p,p.abs()],1).float()
        elif d.group=="healthcare":
            anchor=torch.stack([p.clamp(-4,4),p.sign()],1).float()
        elif d.group=="weather":
            anchor=torch.cat([old[:,:2],new[:,:2]],1)
        else:
            anchor=c[:,[4,5,6,7]]
        if arm=="no_anchor":
            anchor=torch.zeros_like(anchor)
        if arm=="raw_labels":
            anchor=self.context("cases")[1][0]
        h=torch.zeros_like(self.shape) if arm=="no_encoder" else self.shape
        ctx=torch.cat([c,old,new,anchor],1)
        return h,(anchor,c,torch.cat([old,new],1)),ctx,p

    def terms(self,arm,train):
        ix=self.ix if train else self.q
        h,views,ctx,p=self.context(arm)
        # Content support sets a local length scale. Learn residual distance and view relevance.
        fixed=[distance(v,ix,self.tr) for v in views]
        labels=transfer(self.d.group,self.views["actual"],p,self.tr,ix)
        return h,ctx,fixed,ix,self.tr,labels

    def fit(self,arm,seed,folder):
        torch.manual_seed(seed)
        h,ctx,fixed,idx,tr,labels=self.terms(arm,True)
        net=Metric(h.size(1),ctx.size(1)).to(self.dev)
        opt=torch.optim.AdamW(net.parameters(),lr=PARAM["lr"],weight_decay=PARAM["weight_decay"])
        losses=[]
        for _ in range(PARAM["epochs"]):
            sim=net(h,ctx,fixed,idx,tr).masked_fill(~self.causal,-torch.inf)
            matching=(labels==self.y[idx,None]).float()
            p=(sim.softmax(1)*matching).sum(1)
            loss=-(p+.01).log().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        path=folder/f"{arm}_s{seed}.pt"
        with path.open("xb") as f:
            torch.save(net.state_dict(),f)
        net.load_state_dict(torch.load(path,map_location=self.dev,weights_only=True))
        return net,dict(loss=losses,relevance=net.relevance.detach().exp().tolist(),weights=gd.sha(path))

    @torch.no_grad()
    def predict(self,net,arm):
        h,ctx,fixed,idx,tr,labels=self.terms(arm,False)
        sim=net(h,ctx,fixed,idx,tr)
        if arm in ("no_metric","only_anchor"):
            sim=-sum(fixed) if arm=="no_metric" else -fixed[0]
        if arm in ("cosine","top5"):
            sim=self.h[idx]@self.h[tr].T
            labels=self.y[None,:].expand(len(idx),-1)
        if arm=="raw_labels":
            labels=self.y[None,:].expand(len(idx),-1)
        if arm=="all_cases":
            sim=torch.zeros_like(sim)
        p,top,w=read(sim,labels,self.d.k,5 if arm=="top5" else (len(tr) if arm=="all_cases" else PARAM["topk"]))
        if arm=="contrast":
            # Similarity to a matched number of supports and counterexamples per possible outcome.
            # If fewer than five exist the missing slots contribute zero mass.
            winners=[]
            for cls in range(self.d.k):
                mask=sim.masked_fill(labels!=cls,-torch.inf)
                winners.append(torch.argsort(mask,descending=True,stable=True)[:,:5])
            top=torch.cat(winners,1)
            candidates=torch.arange(self.d.k,device=self.dev).repeat_interleave(5)
            evidence=sim.gather(1,top).masked_fill(labels.gather(1,top)!=candidates,-torch.inf)
            w=evidence.softmax(1)
            p=w.reshape(len(idx),self.d.k,5).sum(2)
        return [a.cpu().numpy() for a in (p,tr[top],w,labels.gather(1,top))]
