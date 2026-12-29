"""Causal accumulation of asynchronous return gaps and class-aware interval decoding."""
import numpy as np
import torch
from bias_calendar import tokyo_sessions

LAGS=12
DF=5
STEPS=128
METHODS=dict(state="增加当日波动率调节",instant="单日输入，重拟合",reset="冻结参数，清空前日状态",
    gap="只累积基金价差",us="只用上期标普",flat="异步累积与区间决策（主）",noclock="去交易日历",
    sameclock="单日价差，沿用旧结果迁移并加日历",direct="直接按 ±1% 判断基金价差",
    maximum="同分布取最高概率",adjust="同分布除以训练先验",case_adj="旧案例除以训练先验",
    case_grad="旧案例只改区间决策",lagged="无约束分布滞后回归",logit="相同原始输入多项逻辑回归",
    log_grad="相同输入逻辑回归加区间决策",neutral="全部报中性",
    no_llm="上轮仅案例",lr="历史与外部数值回归",domain="历史领域回归",transport="上轮波动方向解耦")
EXISTING=dict(protected="上轮回退（对照）",single="单独 DeepSeek",original="TimeCAP 换用 DeepSeek",
              adaptive="上轮语言改票",llm="原五例票")
TRAINED={"state","instant","reset","gap","us","flat","noclock","maximum","adjust","lagged","logit",
         "log_grad","lr","domain","original","llm","protected"}
VARIANTS=("state","instant","gap","us","flat","noclock","lagged","instant_flat","us_flat","lagged_flat","noclock_flat","gap_flat","no_gap_flat","raw_flat","fxfree_flat","periodic","vanilla")
METHODS.update(instant_flat="去跨日状态并重训",us_flat="只用上期标普，等尺度",lagged_flat="同输入自由滞后，等尺度",noclock_flat="去交易日历，等尺度",gap_flat="只累积基金差，等尺度",no_gap_flat="去基金价差，保留标普与汇率",raw_flat="基金不减当地收益",fxfree_flat="去独立汇率项",periodic="固定等权累积",vanilla="连续收益均方回归",stale="主模型只改用前一天的价差序列")
TRAINED.update(set(VARIANTS)|{"periodic","vanilla","stale"})


def signed_inputs(d,s):
    """d.x ends on the previous US session. The ETF quotes use the same clock."""
    us=100*(d.x[:,-1,0]/d.x[:,-2,0]-1)
    vix=d.x[:,-1,1]
    assert (vix>0).all() and (s.issued<=s.cut[:,None]).all() and (s.cut<d.dates).all()
    jp=d.ds.endswith("nikkei")
    if jp:
        currency=s.events[:,3]
        local=100*(d.x[:,-1,2]/d.x[:,-2,2]-1)
        neutral_fx=100*((100+s.events[:,1])/(100+currency)-1)
        np.testing.assert_allclose(s.p,.5*(neutral_fx+s.events[:,2])-local,atol=1e-6)
        impulse=np.c_[s.p,us,-currency]
        clock=tokyo_sessions(s.cut,d.dates)
    else:
        # The target closes with the US ETFs. There is no later session here.
        # Negative control: market breadth and credit dislocations plus last return.
        impulse=np.c_[s.events[:,1]-us,us,s.events[:,3]]
        clock=np.ones(len(us),int)
    assert s.ok.all() and (d.dates[1:]>d.dates[:-1]).all()
    ends=s.cut.astype("datetime64[D]")
    ok=(ends[1:]==d.dates[:-1].astype("datetime64[D]"))
    segment=np.r_[0,(~ok).cumsum()]
    ix=np.arange(len(us))[:,None]-np.arange(LAGS)[None,:]
    valid=(ix>=0)&(segment[ix.clip(min=0)]==segment[:,None])
    lags=impulse[ix.clip(min=0)]*valid[:,:,None]
    return lags,clock,vix/np.median(vix[d.tr]),jp,valid


def gradient(prob,cal):
    """Marginal gain of expected macro F1. Only past calibration probabilities enter costs."""
    p=prob[cal]
    freq=p.mean(0)
    mass=freq.clone()
    tp=(p*p).mean(0)
    for k in range(STEPS):
        total=(freq+mass).clamp(min=1.e-10)
        gain=(p-tp/total)/total
        decision=torch.nn.functional.one_hot(gain.argmax(1),3).double()
        alpha=2./(k+2)
        mass=mass.lerp(decision.mean(0),alpha)
        tp=tp.lerp((decision*p).mean(0),alpha)
    total=(freq+mass).clamp(min=1.e-10)
    return ((prob-tp/total)/total).argmax(1),torch.stack([freq,mass,tp])


def decode(theta,lags,clock,vol,jp,arm,reset=False):
    """A shared retention factor for all innovations. No concentration on future query rows."""
    length=lags.shape[1]
    w=theta[:3]
    if jp:
        w=w.sigmoid()
    if arm.startswith("gap"):
        w=w*theta.new_tensor([1.,0.,0.])
    if arm.startswith("us"):
        w=w*theta.new_tensor([0.,1.,0.])
    if arm=="no_gap_flat":
        w=w*theta.new_tensor([0.,1.,1.])
    if arm=="fxfree_flat":
        w=w*theta.new_tensor([1.,1.,0.])
    rho=theta[3].sigmoid() if not arm.startswith(("instant","us")) and not reset else theta.new_tensor(0.)
    if arm=="periodic":
        rho=theta.new_tensor(1.)
    if arm.startswith("lagged"):
        mean=(lags*theta[6:].view(length,3)).sum((1,2))
    else:
        gain=rho**torch.arange(length,device=lags.device)
        mean=(lags@w*gain).sum(1)
    n=torch.ones_like(clock) if arm.startswith("noclock") else clock
    power=theta[4].sigmoid() if not arm.endswith("flat") and arm not in ("periodic","vanilla") else theta.new_tensor(0.)
    sigma=theta[5].exp()*vol**power*n.clamp(min=1).sqrt()
    return mean,sigma,n,w,rho,power


def regression(data,target,train,arm,seed):
    lags,clock,vol,jp=data
    torch.manual_seed(seed)
    size=6+3*LAGS if arm.startswith("lagged") else 6
    theta=(torch.randn(size,dtype=lags.dtype,device=lags.device)*.025).requires_grad_()
    opt=torch.optim.LBFGS([theta],lr=1.,max_iter=200,tolerance_change=1e-11,line_search_fn="strong_wolfe")
    def loss():
        opt.zero_grad()
        mu,s,n,*_=decode(theta,lags[train],clock[train],vol[train],jp,arm)
        z=(target-mu)/s
        nll=s.log()+.5*(DF+1)*(z.square()/DF).log1p()
        if arm=="vanilla":
            nll=s.log()+.5*z.square()
        penalty=(theta[6:].square().sum() if arm.startswith("lagged") else
                 theta[:3].square().sum() if not jp else theta.new_tensor(0.))
        value=nll[n>0].sum()+5*penalty
        value.backward()
        return value
    opt.step(loss)
    obj=float(loss().detach())
    assert np.isfinite(obj)
    return theta.detach(),obj


@torch.no_grad()
def posterior(theta,data,target,train,q,arm,reset=False):
    mu,s,n,w,rho,power=decode(theta,*data,arm,reset)
    # Symmetric Student-t distribution with 5 degrees of freedom.
    # Integral of cos^4 from 0 to atan(z/sqrt(5)), normalized to total mass one.
    assert DF==5
    def cdf(z):
        if arm=="vanilla":
            return torch.special.ndtr(z)
        a=torch.atan(z/np.sqrt(DF))
        return .5+(a+2/3*torch.sin(2*a)+torch.sin(4*a)/12)/torch.pi
    low=cdf((-1-mu[q])/s[q])
    high=cdf((mu[q]-1)/s[q])
    p=torch.stack([low,1-low-high,high],1)
    p=torch.where((n[q]==0)[:,None],p.new_tensor([0.,1.,0.]),p)
    assert torch.isfinite(p).all() and p.min()>=-1e-12
    return p,dict(location=mu[q],scale=s[q],retention=rho,weights=w,exponent=power)


def as_tensor(data,dev):
    x,clock,vix,jp,valid=data
    return tuple(torch.as_tensor(a,dtype=torch.float64,device=dev) for a in [x,clock,vix])+(jp,)

