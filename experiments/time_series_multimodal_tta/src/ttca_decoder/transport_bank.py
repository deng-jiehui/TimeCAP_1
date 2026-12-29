"""Frozen case bank, transferable shocks and independent risk / sign decisions."""
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn.functional import one_hot
import ground_data as gd
from paper_evidence import sources, history
from paper_memory import bank
from paper_decode import shared,edit
from case_memory import distance

K=32
NAMES=dict(protected="修正方案",fallback_only="只修负对照回退，保留旧语言票",
    transport="新迁移分支独立读出",routed="新迁移加负对照回退",
    noscale="取消金融波动尺度",flat="金融三类直接取最大",
    unbiased="金融按三类训练先验修正",unbalanced="不校正事件发生率",
    global_sign="金融方向等权，不按事件匹配",simple="只用参照量",
    noexternal="新迁移去外部字段",raw="近邻原类别，无结果迁移",
    noprofile="去掉天气分时形状和报文一致性",nooffset="去掉天气预报偏差迁移",
    noanchor="去掉位置参照",old_noexternal="旧案例去外部证据，不投票",
    old_raw="旧案例去迁移，不投票",collapsed="一律预测训练最多类",
    local_split="仅拆旧案例的波动与方向",risk_filter="波动率只筛原模型的涨跌",
    conditional="波动分支判断越线，原模型有方向时沿用",
    guarded_history="修正方案去外部信息",guarded_raw="修正方案去案例迁移",
    revote="新迁移再加入原语言票",admitted="训练期检验后接入新迁移")
PRIMARY=[("protected",k) for k in ("original","adaptive","no_llm","fallback_only","single","lr")]
PAIRS=PRIMARY+[("protected",k) for k in ("domain","llm","guarded_history","guarded_raw")]
PAIRS+=[("no_llm","old_noexternal"),("no_llm","old_raw")]
PAIRS += [("fallback_only","adaptive"),("no_llm","adaptive"),("original","adaptive"),
          ("admitted","protected"),("routed","protected"),("transport","revote")]
PAIRS += [("transport",k) for k in ("original","adaptive","no_llm","single","lr","domain",
          "noscale","flat","unbiased","unbalanced","global_sign","simple","noexternal",
          "raw","noprofile","nooffset","noanchor","collapsed","local_split","conditional","risk_filter")]
PAIRS += [("conditional","original"),("risk_filter","original"),("local_split","no_llm")]
PAIRS += [("transport","protected"),("transport","fallback_only"),("admitted","original"),("routed","original"),
          ("admitted","adaptive"),("routed","adaptive"),("transport","routed")]
PREV=("original","single","llm","lr","domain","adaptive","no_llm")
EXTRA=[("protected","joint_guard"),("protected","appended"),("transport","joint_guard")]
FIXED=set(NAMES)-{"protected","fallback_only","admitted","routed","revote","risk_filter","conditional",
                  "guarded_history","guarded_raw"}


def route(eligible,original,case):
    """No sample-wise override. Never grant a new vote to a failed control."""
    assert original.shape==case.shape and original.ndim==2 and original.shape[0]==3
    return (case if eligible else original).copy()


def profile(d,src):
    """Pair each six-hour probability with simultaneous TAF coverage and prior guidance."""
    pieces={}
    for spec,f in sources(src/"agent",d.ds):
        frame=f.set_index("date").reindex(d.dates)
        if spec["tool"]=="mos":
            p=frame[["p1","p2","p3","p4"]].to_numpy(float)/100
            pieces[spec["cycle"]]=p
        else:
            rain=frame[[f"rain_q{i}" for i in range(1,5)]].to_numpy(float)
            cover=frame[[f"covered_q{i}" for i in range(1,5)]].to_numpy(float)
    prev,latest=pieces[12],pieces[18]
    now=np.where(np.isfinite(latest),latest,prev)
    covered=(cover>0)&np.isfinite(rain)
    valid=np.isfinite(now)
    agree=np.where(covered&valid,rain-now,np.nan)
    shape=now-np.nan_to_num(now).sum(1,keepdims=True)/valid.sum(1,keepdims=True).clip(1)
    return np.c_[shape,latest-prev,agree]


def subset(d,s,train,q):
    """Historical outcome levels are sliced from the original training side only."""
    assert np.array_equal(train,np.arange(len(train))) and max(train)<min(q)
    indices=np.r_[train,q]
    h=SimpleNamespace(ds=d.ds,group=d.group,k=d.k,tr=train,x=d.x[indices],train_y=d.train_y[train],
                      actual=d.actual[train],q=np.arange(len(train),len(indices)),
                      ids=d.ids[indices],dates=d.dates[indices])
    # Fit scaling on all bank rows. history() needs a contiguous successor for verification.
    v=SimpleNamespace(**{**vars(h),"x":np.concatenate([d.x[:len(train)+1],h.x[len(train):]])})
    compact,actual=history(v)
    np.testing.assert_array_equal(actual,h.actual)
    h.compact=np.delete(compact,len(train),axis=0)
    a=SimpleNamespace(**{k:getattr(s,k)[indices] for k in ("events","p","ok")})
    if hasattr(s,"profile"):
        a.profile=s.profile[indices]
    return h,a


def extend(d,s,f):
    assert d.group=="finance" and max(d.dates)<min(f["dates"])
    start=len(d.x)
    h=SimpleNamespace(**{**vars(d),"x":np.concatenate([d.x,f["x"]]),"q":start+np.arange(len(f["ids"])),
        "ids":np.r_[d.ids,f["ids"]],"dates":np.r_[d.dates,f["dates"]]})
    h.compact,h.actual=history(h)
    np.testing.assert_array_equal(d.actual,h.actual)
    ev=SimpleNamespace(events=np.vstack([s.events,f["events"]]),p=np.r_[s.p,f["pivot"]],
        ok=np.vstack([s.ok,f["issued"]!=""]))
    return h,ev


def shocks(actual,anchor,scale,tr,q):
    if not torch.all(scale>0):
        raise ValueError("Expected positive scale")
    return anchor[q,None]+(actual-anchor[tr])[None,:]*(scale[q,None]/scale[tr][None,:])


def tails(p,conditional,prior):
    """Balanced binary comparison then conditional sign among transported exceedances."""
    event=p[:,0]+p[:,2]
    sign=(conditional[:,2]>conditional[:,0]).long()*2
    action=torch.where(event>prior[0]+prior[2],sign,1)
    return action,event,conditional[:,2]/(conditional[:,2]+conditional[:,0])


def as_array(x):
    return x.detach().cpu().numpy()


def observed_cost(values,tr,q):
    """Masked distances. Blanks contribute a neutral expected squared distance, not a zero observation."""
    hist=values[tr]
    m=torch.nanmean(hist,dim=0)
    scale=torch.nanmean((hist-m)**2,dim=0).sqrt().clamp_min(1.e-6)
    z=((values-m)/scale).clamp(-12,12)
    return torch.nan_to_num((z[q,None]-z[None,tr]).square(),nan=2.).mean(2)


@torch.inference_mode()
def compute(d,s,device):
    """Transport to the query context, keeping bank labels, weights and votes distinct."""
    old=bank(d,s,"full",device)
    scope="local" if d.group=="weather" or d.ds.endswith("sp500") else "pooled"
    prob=old[scope]
    variants={"no_llm":prob.argmax(1),"collapsed":np.full(len(d.q),np.bincount(d.train_y).argmax())}
    for key,arm in [("old_noexternal","no_events"),("old_raw","no_transfer")]:
        variants[key]=bank(d,s,arm,device)[scope].argmax(1)
    audit=dict(prob_old=prob)
    tens=lambda a:torch.as_tensor(a,dtype=torch.float64,device=device)
    tr,q=[torch.as_tensor(ix,device=device) for ix in (d.tr,d.q)]
    y=torch.as_tensor(d.train_y,dtype=torch.long,device=device)
    actual=tens(d.actual)
    prior=one_hot(y,d.k).double().mean(0)
    compact=tens(d.compact)
    hist=distance(compact,q,tr)
    e=tens(gd.scaled(s.events,d.tr))
    local=tens(old["local"])
    def use(name,a):
        variants[name]=as_array(a)
    if d.group=="finance":
        # VIX provides a positive relative scale, its units cancel in the query/bank ratio.
        vol=tens(d.x[:,-1,1])
        anchor=tens(s.p)
        match=hist+distance(e,q,tr)
        def finance(mu,scale,cost):
            r=shocks(actual,mu,scale,tr,q)
            labels=(r>1.).long()+(r>=-1.).long()
            outcomes=one_hot(labels,3).double()
            mass=(outcomes.sum(1)+1/3)/(len(tr)+1)
            weight=(-cost).softmax(dim=1)
            # Only transported tails enter the conditional sign. Keep positive pseudo-counts.
            support=(weight[:,:,None]*outcomes).sum(1)
            eff=weight.square().sum(1).reciprocal()
            cond=(support*eff[:,None]+1/3)/(eff[:,None]+1)
            decision,risk,up=tails(mass,cond,prior)
            return decision,mass,cond,risk,up,weight,labels
        a,p,c,risk,up,w,labels=finance(anchor,vol,match)
        use("transport",a)
        use("local_split",tails(tens(prob),tens(prob),prior)[0])
        use("global_sign",tails(p,p,prior)[0])
        use("unbalanced",tails(p,c,tens([.25,.5,.25]))[0])
        use("flat",p.argmax(1))
        use("unbiased",(p/prior).argmax(1))
        use("noscale",finance(anchor,torch.ones_like(vol),match)[0])
        use("noanchor",finance(anchor*0,vol,match)[0])
        use("noexternal",finance(anchor*0,vol,hist)[0])
        use("simple",(anchor[q]>1.).long()+(anchor[q]>=-1.).long())
        use("raw",local.argmax(1) if d.ds.endswith("sp500") else tens(
            bank(d,s,"no_transfer",device)["local"]).argmax(1))
        # Reconstruct posterior as product of marginal exceedance and conditional direction.
        new_prob=torch.stack([risk*(1-up),1-risk,risk*up],dim=1)
        top=torch.argsort(-w,dim=1,stable=True)[:,:K]
        audit.update(risk=as_array(risk),up=as_array(up),prior=as_array(prior),
            anchor=as_array(anchor[q]),scale=as_array(vol[q]),mass=as_array(p),
            top=as_array(top),weights=as_array(w.gather(1,top)),labels=as_array(labels.gather(1,top)))
    elif d.group=="weather":
        # Transfer the observed calibration error on the local 6-hour peak, without treating it
        # as the event probability for the whole day. Missing guidance reverts to the bank mean.
        peak=tens(s.events[:,3])/100
        peak=torch.where(torch.as_tensor(s.ok[:,:2].any(1),device=device),peak,prior[1])
        mask=np.column_stack([np.repeat(s.ok[:,:1],3,axis=1),
                              np.repeat(s.ok[:,:2].any(1,keepdims=True),3,axis=1),
                              np.repeat(s.ok[:,2:],2,axis=1)])
        v=tens(np.where(mask,s.events,np.nan))
        cost=hist+observed_cost(v,tr,q)+observed_cost(v[:,[0,1,3,4]],tr,q)
        shape=observed_cost(tens(s.profile),tr,q)
        def read(cost,shift):
            top=torch.argsort(cost,dim=1,stable=True)[:,:K]
            w=(-cost.gather(1,top)).softmax(1)
            residual=y[top].double()-shift[top]
            # Same weak smoothing as the old 32-neighbor decoder.
            score=(K*(shift[q]+(w*residual).sum(1))+.5)/(K+1)
            return score.clamp(0.,1.),top,w
        p,top,w=read(cost+shape,peak)
        new_prob=torch.stack([1-p,p],1)
        use("transport",(p>prior[1]).long())
        use("unbalanced",(p>.5).long())
        use("noprofile",(read(cost,peak)[0]>prior[1]).long())
        use("nooffset",(read(cost+shape,peak*0)[0]>prior[1]).long())
        use("raw",(read(cost+shape,peak*0)[0]>.5).long())
        use("simple",(peak[q]+(y[tr]-peak[tr]).mean()>prior[1]).long())
        use("noexternal",(read(hist,peak*0)[0]>prior[1]).long())
        variants["noanchor"]=variants["nooffset"]
        audit.update(anchor=as_array(peak[q]),top=as_array(top),weights=as_array(w),
            labels=as_array(y[top]),prior=as_array(prior))
    else:
        # In a binary level-crossing task the full-bank increment distribution is unchanged.
        new_prob=tens(prob)
        variants.update(transport=variants["no_llm"],raw=variants["old_raw"],
            noexternal=variants["old_noexternal"],noanchor=variants["old_raw"],
            simple=(s.p[d.q]>0).astype(int))
        audit.update(anchor=s.p[d.q],prior=as_array(prior))
    # Single-domain interventions leave the other domains at the full new decoder.
    if d.group!="weather":
        for name in ("noprofile","nooffset"):
            variants[name]=variants["transport"]
    if d.group!="finance":
        for name in ("noscale","flat","unbiased","global_sign","local_split"):
            variants[name]=variants["transport"]
    if d.group=="healthcare":
        variants["unbalanced"]=variants["transport"]
    assert FIXED<=set(variants)
    assert np.allclose(as_array(new_prob).sum(1),1) and np.isfinite(as_array(new_prob)).all()
    audit["prob_new"]=as_array(new_prob)
    return {name:shared(p) for name,p in variants.items()},audit


def assemble(cases,audit,base,eligible,margin,admit):
    prev,new=cases["no_llm"],cases["transport"]
    original=base["original"]
    old=edit(shared(audit["prob_old"]),base["llm"],margin)
    # Reintroduce the five-example vote only when the new decoder's chosen class lacks the
    # old margin against the vote. Using argmax here would change the balanced decision too.
    vote=base["llm"]
    p=audit["prob_new"]
    ix=np.arange(len(p))
    gap=p[ix,new]-p[ix,vote]
    if p.shape[1]==3:
        filtered=np.where(new==1,1,original)
        conditional=np.where((new!=1)&(original!=1),original,new)
    else:
        filtered,conditional=original,new
    return {**cases,**base,"adaptive":old,
        "protected":route(eligible,original,prev),
        "fallback_only":route(eligible,original,old),
        "routed":route(eligible,original,new),
        "admitted":route(eligible,original,new if admit else prev),
        "guarded_history":route(eligible,original,cases["old_noexternal"]),
        "guarded_raw":route(eligible,original,cases["old_raw"]),
        "conditional":conditional,"risk_filter":filtered,
        "revote":np.where(gap>margin,new,vote)}
