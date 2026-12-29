"""Train a shared threshold law outside the seven target tasks. No target loaders."""
import argparse
import csv
from pathlib import Path
from time import monotonic
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from ground_baseline import device
from ground_reader import metadata, publish
import ground_data as gd
from unify_model import Decoder, increments, MIX, HIDDEN
from unify_sources import sources

MODES = ('law','flat','static','shuffled','gaussian')
OUTPUT = gd.AREA/'runs_timecap_ttca'/'timecap_unify_m3_d48_lr-2e3_bs512_i1800_s2022-26'


def table(path,items):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def pack(trajectories,dev):
    # Every source uses its first 17 measurements and up to four subsequent steps.
    # Training mixtures are balanced across fields, not across record counts.
    output = []
    for a in trajectories:
        t = torch.tensor(a,dtype=torch.float,device=dev)
        h,s = increments(t[:,:17])
        z = (t[:,17:]-t[:,16:17])/(s*torch.arange(1,5,device=dev).sqrt())
        use = s[:,0]>1.e-6
        output.append(torch.cat([h,z.clamp(-100,100)],1)[use])
    lengths = torch.tensor([len(a) for a in output],device=dev)
    assert (lengths>0).all()
    return torch.cat(output),lengths,lengths.cumsum(0)-lengths


def batch(data,size,step,shuffle):
    a,lengths,start = data
    dev = a.device
    src = torch.randint(len(lengths),(size,),device=dev)
    def draw():
        return a[start[src]+(torch.rand(size,device=dev)*lengths[src]).long()]
    r = draw()
    future = draw()
    row = future if shuffle else r
    # Random reflections preserve signed dynamics. One quarter are random
    # walks constructed by flipping individual signs of source increments.
    sign = torch.randint(2,(size,1),device=dev)*2-1
    h,y = r[:,:16]*sign,row[:,16:]*sign
    walk = torch.rand(size,1,device=dev)<.25
    noise = torch.randint(2,(size,20),device=dev)*2-1
    h = torch.where(walk,h*noise[:,:16],h)
    root = torch.arange(1,5,device=dev).sqrt()
    dy = F.pad(y*root,(1,0)).diff(dim=1)
    y = torch.where(walk,((dy*noise[:,16:])@torch.ones(4,4,device=dev).triu())/root,y)
    mask = (torch.rand(size,1,device=dev)>.25).float()
    slots = 1 if step%2==0 else 4
    # Multiple randomized limits supervise the entire conditional CDF.
    b = torch.randn(size,5,1,device=dev)*1.2
    cuts = b+torch.randn(size,1,slots,device=dev)*.6
    truth = (y[:,None,:slots]<=cuts).all(-1).float()
    return (h,mask,cuts),truth


@torch.no_grad()
def validate(net,cal):
    result = []
    a,n,offsets = cal
    for i,(start,size) in enumerate(zip(offsets.tolist(),n.tolist())):
        u = a[start:start+size]
        h,z = u[:,:16],u[:,16:]
        outcomes = []
        for k in (1,4):
            c = u.new_tensor([-.5,.5])[None,:,None].expand(size,2,k)
            p = net.probabilities(h,torch.ones_like(h[:,:1]),c)
            y = (z[:,:k].amax(1,True)>c[:,:,0]).long().sum(1)
            t,prob = y.cpu().numpy(),p.cpu().numpy()
            auc = roc_auc_score(t,prob,multi_class='ovr') if len(set(t))==3 else None
            outcomes.append(dict(field=i,slots=k,rows=size,auc=auc,loss=float(F.nll_loss(p.log(),y)),
                                 **gd.metrics(t,prob.argmax(1),3)))
        result.extend(outcomes)
    return result


def run(a):
    tic = monotonic()
    a.out.mkdir(parents=True)
    dev = device(a.physical)
    torch.manual_seed(2026)
    np.random.seed(2026)
    streams = sources()
    for s in streams.values():
        assert s.info['cal']['last'] < '2012-06-01'
    train,cal = (pack([getattr(s,k) for s in streams.values()],dev) for k in ['train','cal'])
    cfg = f'm{MIX}_d{HIDDEN}_lr{a.lr:g}_bs{a.batch}_i{a.steps}'
    prefix = a.out/'weights'/cfg
    prefix.mkdir(parents=True)
    spec = dict(cfg=cfg,steps=a.steps,lr=a.lr,batch=a.batch,weight_decay=.01,seeds=gd.SEEDS,
                device=torch.cuda.get_device_name(),physical=a.physical,logical=gd.GPU[a.physical],
                seeds_split=2026,modes=MODES,optimizer='AdamW grad-norm 1. cosine to lr/10. Fixed end.',
                primary='law, trained outside all target domains, all weights frozen',
                fields=list(streams),sources={name:s.info for name,s in streams.items()},
                train_usable=train[1].tolist(),cal_usable=cal[1].tolist(),
                code={p.name:gd.sha(p) for p in [Path(__file__),gd.HERE/'unify_model.py',gd.HERE/'unify_sources.py']})
    metadata(a.out/'training.json',spec)
    rows = []
    for seed in gd.SEEDS:
        for mode in MODES:
            start = monotonic()
            torch.manual_seed(seed)
            net = Decoder('law' if mode=='shuffled' else mode).to(dev)
            opt = torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01,fused=True)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=a.lr*.1)
            torch.manual_seed(seed+1000)
            for step in range(a.steps):
                x,y = batch(train,a.batch,step,mode=='shuffled')
                prob = net(*x)
                loss = F.binary_cross_entropy(prob.clamp(1e-6,1-1e-6),y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                schedule.step()
            assert torch.isfinite(loss)
            net.eval()
            stats = validate(net,cal)
            path = prefix/f'{mode}_{seed}.pt'
            publish(path,lambda f:torch.save(net.state_dict(),f))
            seconds = monotonic()-start
            for r in stats:
                rows.append(dict(seed=seed,mode=mode,seconds=seconds,source=spec['fields'][r['field']],**r))
            print(seed,mode,'cal F1 %.4f'%np.mean([r['macro_f1'] for r in stats]),
                  'NLL %.4f'%np.mean([r['loss'] for r in stats]),'sec %.2f'%seconds,flush=True)
    table(a.out/'source_calibration.csv', rows)
    metadata(a.out/'train_lock.json',dict(seconds=monotonic()-tic,
        files={str(p.relative_to(a.out)):gd.sha(p) for p in a.out.rglob('*') if p.is_file()}))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUTPUT)
    p.add_argument('--physical',type=int,required=True,choices=list(gd.GPU))
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--batch',type=int,default=512)
    p.add_argument('--steps',type=int,default=1800)
    run(p.parse_args())
