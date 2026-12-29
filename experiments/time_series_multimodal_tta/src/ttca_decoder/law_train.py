"""One-factor and 2x2 ablations. No target labels, no new hyperparameter search."""
import argparse
import math
from pathlib import Path
from time import monotonic
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import ndtri

from unify_train import gd,device,OUTPUT,pack,batch,sources,table,validate,metadata,publish
from unify_model import Decoder,features,integrate
from unify_freeze import verify,seal,weights

MODES = ('full','constant','one','constant_one','factor','nested','diagonal','grid',
         'no_walk','spline','ordered')
STORED = ('flat','static','shuffled','gaussian')
DESIGN = dict(steps=1800,batch=512,lr=.002,weight_decay=.01,grad_clip=1.,stop=.0002)
CFG = 'm3_d48_lr0.002_bs512_i1800'
OUT = OUTPUT.parent/'timecap_law_ablation_m3_d48_lr-2e3_bs512_i1800_s2022-26'


class Variant(Decoder):
    """Keep identical RNG and common parameters. Inactive rows do not enter the loss."""
    def __init__(self,mode):
        super().__init__()
        self.arm=mode
        if mode=='ordered':
            # Stronger control with horizon-specific shift and log scale (six extra parameters).
            self.offset=torch.nn.Parameter(torch.zeros(2,3))

    def rho(self,h,valid):
        if self.arm in ('constant','constant_one'):
            return 1+F.softplus(self.head.bias[-1]).expand(len(h),1)
        return 1+F.softplus(self.head(self.encoder(features(h,valid)))[:,[-1]])

    def forward(self,h,valid,cuts,pooling='learned'):
        if self.arm in ('full','diagonal','grid','no_walk'):
            return super().forward(h,valid,cuts,pooling)
        if self.arm in ('factor','nested'):
            return super().forward(h,valid,cuts,'independent' if self.arm=='factor' else 'nested')
        a=self.head(self.encoder(features(h,valid)))
        w,mu,scale=a[:,:-1].chunk(3,-1)
        r=self.head.bias[-1].expand(len(h)) if self.arm in ('constant','constant_one') else a[:,-1]
        rho=(1+F.softplus(r))[:,None,None]
        c=cuts.unsqueeze(-1)
        if self.arm=='spline':
            # 9-bin monotone piecewise-linear CDF in a fixed arctangent coordinate.
            u=(.5+torch.atan(c)/math.pi)*9
            ramps=(u-torch.arange(9,device=c.device)).clamp(0,1)
            f=(ramps*a[:,:9].softmax(-1)[:,None,None,:]).sum(-1)
        else:
            if self.arm=='ordered':
                offset=F.pad(self.offset,(1,0))[:,:cuts.size(-1)]
                c=(c-offset[0,:,None])*torch.exp(-offset[1,:,None])
            z=(c-mu[:,None,None,:])*torch.exp(-scale[:,None,None,:].clamp(-4,3))
            if self.arm in ('one','constant_one'):
                f=z[...,0].sigmoid()
            else:
                f=(w.softmax(-1)[:,None,None,:]*z.sigmoid()).sum(-1)
        return integrate(f,rho)


def draw(data,size,step):
    """Same random tensors as unify_train.batch. Also emit the three supervisory interventions."""
    a,lengths,start=data
    dev=a.device
    src=torch.randint(len(lengths),(size,),device=dev)
    def sample():
        return a[start[src]+(torch.rand(size,device=dev)*lengths[src]).long()]
    raw=sample()
    sample()  # consume the control draw on every step
    sign=torch.randint(2,(size,1),device=dev)*2-1
    original,observed=raw[:,:16]*sign,raw[:,16:]*sign
    walk=torch.rand(size,1,device=dev)<.25
    noise=torch.randint(2,(size,20),device=dev)*2-1
    h=torch.where(walk,original*noise[:,:16],original)
    root=torch.arange(1,5,device=dev).sqrt()
    dy=F.pad(observed*root,(1,0)).diff(dim=1)
    y=torch.where(walk,((dy*noise[:,16:])@torch.ones(4,4,device=dev).triu())/root,observed)
    mask=(torch.rand(size,1,device=dev)>.25).float()
    slots=1 if step%2==0 else 4
    b=torch.randn(size,5,1,device=dev)*1.2
    eps=torch.randn(size,1,slots,device=dev)*.6
    return h,mask,y,b,eps,original,observed


def example(draws,mode,grid):
    h,mask,y,b,eps,original,observed=draws
    if mode=='no_walk':
        h,y=original,observed
    if mode=='diagonal':
        # Full diagonal supervision with unchanged marginal threshold variance.
        cuts=(b*math.sqrt(1.25)).expand(-1,-1,eps.size(-1))
    elif mode=='grid':
        # Fix the common threshold quantiles; retain the same random per-slot jitter.
        cuts=grid+eps
    else:
        cuts=b+eps
    return (h,mask,cuts),(y[:,None,:cuts.size(-1)]<=cuts).all(-1).float()


def load_model(out,mode,seed,dev):
    if mode in STORED:
        return weights(OUTPUT,mode,seed,dev)
    net=Variant(mode).to(dev)
    path=out/'weights'/CFG/f'{mode}_{seed}.pt'
    net.load_state_dict(torch.load(path,map_location=dev,weights_only=True))
    return net.eval()


def run(opt):
    tic=monotonic()
    dev=device(opt.physical)
    np.random.seed(2026)
    torch.manual_seed(2026)
    root=opt.out
    prefix=root/'weights'/CFG
    prefix.mkdir(parents=True)
    frozen=verify(OUTPUT,'train_lock.json')
    old=gd.read(OUTPUT/'training.json')
    for key,digest in old['code'].items():
        assert gd.sha(gd.HERE/key)==digest
    assert (old['cfg'],old['seeds'])==(CFG,list(gd.SEEDS))
    data=sources()
    assert old['fields']==list(data) and all(old['sources'][k]==s.info for k,s in data.items())
    tr,cal=(pack([getattr(s,key) for s in data.values()],dev) for key in ('train','cal'))
    grid=torch.as_tensor(ndtri([.1,.3,.5,.7,.9])*1.2,device=dev,dtype=torch.float)[None,:,None]
    metadata(root/'training.json',dict(previous=frozen,code=gd.sha(__file__),physical=opt.physical,
        logical=gd.GPU[opt.physical],gpu=torch.cuda.get_device_name(),seeds=gd.SEEDS,
        modes=MODES,archived=STORED,source_config=old['cfg'],design=DESIGN,
        optimizer='AdamW cosine, no early stop; paired source draws; reinitialize with same seed',
        grid=grid.flatten().tolist(),thresholds='diagonal preserves variance; grid retains jitter'))
    rows=[]
    for seed in gd.SEEDS:
        tick=monotonic()
        for step in (0,1):
            torch.manual_seed(seed)
            a,b=batch(tr,512,step,False)
            torch.manual_seed(seed)
            c,d=example(draw(tr,512,step),'full',grid)
            assert all(torch.equal(t,u) for t,u in zip((*a,b),(*c,d)))
        # One bank of minibatches per seed ensures exact pairing and avoids repeated I/O.
        torch.manual_seed(seed+1000)
        batches=[draw(tr,DESIGN['batch'],i) for i in range(DESIGN['steps'])]
        print('draws',seed,round(monotonic()-tick,2),flush=True)
        for arm in MODES:
            t=monotonic()
            torch.manual_seed(seed)
            model=Variant(arm).to(dev)
            optim=torch.optim.AdamW(model.parameters(),lr=DESIGN['lr'],weight_decay=.01,fused=True)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,DESIGN['steps'],eta_min=.0002)
            for work in batches:
                x,y=example(work,arm,grid)
                p=model(*x)
                loss=F.binary_cross_entropy(p.clamp(1e-6,1-1e-6),y)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optim.step()
                sched.step()
            assert torch.isfinite(loss)
            model.eval()
            if arm=='full':
                old_net=weights(OUTPUT,'law',seed,dev)
                for k,v in old_net.state_dict().items():
                    assert torch.equal(v,model.state_dict()[k]),('replication',k)
            result=validate(model,cal)
            publish(prefix/f'{arm}_{seed}.pt',lambda f:torch.save(model.state_dict(),f))
            elapsed=monotonic()-t
            for r in result:
                rows.append(dict(arm=arm,seed=seed,seconds=elapsed,source=list(data)[r['field']],**r))
            print(seed,arm,'seconds %.2f'%elapsed,'cal NLL %.5f'%np.mean([r['loss'] for r in result]),flush=True)
        del batches
    table(root/'calibration.csv',rows)
    seal(root,'train_lock.json',tic)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--physical',type=int,required=True,choices=list(gd.GPU))
    p.add_argument('--out',type=Path,default=OUT)
    run(p.parse_args())
