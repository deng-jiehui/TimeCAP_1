"""Lock the domain-blind forecasts first. Supervised controls run in a separate process."""
import argparse
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from ground_baseline import device
from ground_reader import metadata,publish
from unify_model import Decoder,decide,normal
from unify_train import MODES,OUTPUT,table
from unify_data import gd, inputs, EARLY
import unify_external as ext
from unify_queries import query

BLOCKS = dict(weather=8,finance=3,healthcare=1,ett=24,turkey_power=7,istanbul_traffic=6)
SEEDS = gd.SEEDS
H = 64
GROUPS = ['weather','finance','healthcare']
# The two indices share the same raw panel. Both must leave together.
FOLDS = {g:([*EARLY] if g=='weather' else [ds for ds in gd.DS if ds.split('_')[0]!=g]) for g in GROUPS}
ARMS = ('unified','fixed','flat','gaussian','static','shuffled','independent','nested','stale','init')
EXTRA = ('transfer','transfer_flat','local','local_flat')
TUNE = dict(lr=.0005,iters=64)
CODE = ['unify_freeze','unify_model','unify_queries','unify_external','unify_data','unify_train','unify_llm',
        'ground_score','unify_stats','bias_archive','paper_evidence','bias_calendar']


def payload(path,**values):
    path.parent.mkdir(parents=True,exist_ok=True)
    publish(path,lambda f:np.savez_compressed(f,**values))


def verify(root,name):
    f=root/name
    for key,h in gd.read(f)['files'].items():
        assert gd.sha(root/key)==h,key
    return gd.sha(f)


def seal(root,name,start):
    metadata(root/name,dict(seconds=monotonic()-start,files={
        str(p.relative_to(root)):gd.sha(p) for p in sorted(root.rglob('*')) if p.is_file()}))


def weights(root,mode,seed,dev):
    net = Decoder('law' if mode in ('shuffled','init') else mode).to(dev)
    if mode!='init':
        path = root/'weights'/gd.read(root/'training.json')['cfg']/f'{mode}_{seed}.pt'
        net.load_state_dict(torch.load(path,map_location=dev,weights_only=True))
    return net.eval()


def block(q,ix):
    assert ix[0]>H and np.all(np.diff(ix)==1)
    return q.slice(slice(ix[0]-H,ix[-1]+1))


def value(p,ix):
    assert p.size(0)==len(ix)+H and torch.isfinite(p).all() and p.min()>=0
    torch.testing.assert_close(p.sum(1),torch.ones_like(p[:,0]),rtol=0,atol=1.e-6)
    dec = decide(p,H)
    # Prefix check covers the query, 64 preceding model outputs and no future.
    torch.testing.assert_close(dec[:1],decide(p[:H+1],H))
    return p[H:].cpu().numpy(),dec.cpu().numpy()


@torch.inference_mode()
def blind(root,dev,physical):
    start = monotonic()
    frozen = verify(root,'train_lock.json')
    info = gd.read(root/'training.json')
    for key,digest in info['code'].items():
        assert gd.sha(gd.HERE/key)==digest
    assert info['seeds']==list(SEEDS)
    claims = dict(primary='unified minus flat, fixed and static on equal7 then independent equal4: RPS, macro-F1. Report all.',
                  tests='paired circular bootstrap; McNemar exact majority, lowest index breaks ties. No test selection.',
                  same_checkpoint='no fine tuning, no historical class labels, 64 preceding posteriors; every task',
                  extra='transfer vs transfer_flat on sources other than the whole target domain. local uses target train only.',
                  llm='one DeepSeek no-example vote per unique input with and without mean probability + majority. No threshold search.',
                  independent='raw next value vs last observation +/- 0.5 * RMS of last 16 changes; rolling forecasts. No refit.',
                  timing='Source cal ends before 2012-06. Adaptation source targets finish before 64-query warmup, buffered.',
                  repeats=5000,seeds=SEEDS,block=BLOCKS,sensitivity="four times the frozen block length (ETT 168)",contexts=H,arms=ARMS,extra_arms=EXTRA,folds=FOLDS,
                  optional=TUNE,train_lock=frozen,gpu=torch.cuda.get_device_name(),physical=physical,logical=gd.GPU[physical],
                  code={k+'.py':gd.sha(gd.HERE/(k+'.py')) for k in CODE})
    metadata(root/'protocol.json',claims)
    rows=[]
    for ds in [*gd.DS,*ext.names]:
        t0 = monotonic()
        torch.manual_seed(2026)
        d = inputs(ds) if ds in gd.DS else ext.windows(ds)
        ix = d.test
        assert d.dates[ix[0]-H-1]>'2012-06-01'
        q = query(d,dev)
        use = block(q,ix)
        data = dict(ids=d.ids[ix],dates=d.dates[ix],clock=getattr(d,'clock',d.dates)[ix])
        # Portable query ledger, including the warm-up probabilities' inputs.
        payload(root/'queries'/(ds+'.npz'),h=use.h.cpu().numpy(),mask=use.mask.cpu().numpy(),
                cuts=use.cuts.cpu().numpy(),dates=d.dates[ix[0]-H:])
        arm = {}
        for seed in SEEDS:
            torch.manual_seed(seed)
            networks = {k:weights(root,k,seed,dev) for k in ('init',*MODES)}
            net = networks['law']
            probabilities = {k:networks[k].probabilities(*use) for k in networks}
            probabilities['unified'] = probabilities.pop('law')
            probabilities.update(fixed=normal(use.cuts),
                stale=net.probabilities(*block(q,ix-1)),
                nested=net.probabilities(*use,pooling='nested'),
                independent=net.probabilities(*use,pooling='independent'))
            assert set(probabilities)==set(ARMS)
            prefix = net.probabilities(*use.slice(slice(0,H+1)))
            torch.testing.assert_close(prefix,probabilities['unified'][:H+1],atol=3e-6,rtol=1e-5)
            for k,p in probabilities.items():
                pr,dec = value(p,ix)
                arm.setdefault(k,[]).append(dec)
                arm.setdefault('prob' if k=='unified' else 'prob_'+k,[]).append(pr)
            arm.setdefault('argmax',[]).append(probabilities['unified'][H:].argmax(-1).cpu().numpy())
            arm.setdefault('fixed_max',[]).append(probabilities['fixed'][H:].argmax(-1).cpu().numpy())
        payload(root/'blind'/(ds+'.npz'),**data,**{k:np.stack(p) for k,p in arm.items()})
        rows.append(dict(task=ds,n=len(ix),start=d.dates[ix[0]],end=d.dates[ix[-1]],seconds=monotonic()-t0))
        print('frozen',ds,len(ix),flush=True)
    table(root/'predict.csv',rows)
    seal(root,'blind_lock.json',start)


def fit(net,banks):
    opt = torch.optim.AdamW(net.parameters(),lr=TUNE['lr'],weight_decay=.01)
    for _ in range(TUNE['iters']):
        terms = []
        for q,y in banks:
            p = net.probabilities(*q)
            terms.append(-p.gather(1,y[:,None]).log().mean())
        loss = torch.stack(terms).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    return loss.item()


def controls(root,dev,physical):
    from unify_data import train_labels,cal_labels
    tic = monotonic()
    verify(root,'blind_lock.json')
    protocol = gd.read(root/'protocol.json')
    assert protocol['code']['unify_freeze.py']==gd.sha(__file__) and protocol['optional']==TUNE
    dest = root/'controls'
    dest.mkdir()
    data = {name:inputs(name) for name in [*gd.DS,*EARLY]}
    q = {name:query(d,dev) for name,d in data.items()}
    plans,log = {},[]
    store = {key:{} for key in gd.DS}
    for name,src in {**FOLDS,**{ds:[ds] for ds in gd.DS}}.items():
        leave = name in GROUPS
        targets = [ds for ds in gd.DS if ds.split('_')[0]==name] if leave else [name]
        assert set(src).isdisjoint(targets) or not leave
        start = min(data[ds].dates[data[ds].test[0]-H-1] for ds in targets)
        stop = str(np.datetime64(start)-np.timedelta64(14,'D'))
        banks,used = [],{}
        for ds in src:
            d = data[ds]
            if leave:
                assert d.group!=name
            ix = d.tr[d.dates[d.tr]<stop] if leave else d.tr
            # For in-domain baselines the history may start during training,
            # but targets and the source train split remain strictly disjoint.
            assert len(ix)>0
            assert d.dates[ix[-1]] < (stop if leave else d.dates[d.test[0]])
            y = train_labels(ds,len(ix))
            banks.append((q[ds].slice(slice(0,len(ix))),torch.tensor(y,device=dev)))
            used[ds] = dict(n=len(ix),last=d.dates[ix[-1]],first=d.dates[ix[0]])
        plans[name] = dict(sources=used,targets=targets,warmup=start,stop=stop)
        for seed in SEEDS:
            for mode in ('law','flat'):
                tick=monotonic()
                key = ('transfer' if leave else 'local')+('_flat' if mode=='flat' else '')
                torch.manual_seed(seed)
                net = weights(root,mode,seed,dev)
                loss = fit(net,banks)
                folder = dest/f"lr{TUNE['lr']:g}_i{TUNE['iters']}"/name
                folder.mkdir(parents=True,exist_ok=True)
                publish(folder/f'{key}_{seed}.pt',lambda f:torch.save(net.state_dict(),f))
                with torch.inference_mode():
                    for ds in targets:
                        d = data[ds]
                        p = net.probabilities(*block(q[ds],d.test))
                        pr,dec = value(p,d.test)
                        store[ds].setdefault(key,[]).append(dec)
                        store[ds].setdefault('prob_'+key,[]).append(pr)
                    # Calibration only for adapted local controls. No held domain
                    # calibration for cross-domain models, even for diagnostics.
                    cal = {}
                    if not leave:
                        t = cal_labels(name)
                        ix = data[name].val[:len(t)]
                        prob = net.probabilities(*q[name].slice(slice(ix[0],ix[-1]+1)))
                        cal = gd.metrics(t,prob.argmax(1).cpu().numpy(),data[name].k)
                    log.append(dict(name=name,model=key,seed=seed,seconds=monotonic()-tick,
                                    train_nll=loss,local_cal=cal))
        print('controls',name,flush=True)
    for ds,arrays in store.items():
        d = data[ds]
        payload(dest/(ds+'.npz'),ids=d.ids[d.test],dates=d.dates[d.test],**arrays)
    metadata(dest/'plans.json',dict(adaptations=plans,physical=physical,logical=gd.GPU[physical],tune=TUNE))
    table(dest/'fit.csv',log)
    seal(root,'lock.json',tic)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUTPUT)
    p.add_argument('--physical',type=int,required=True,choices=list(gd.GPU))
    p.add_argument('stage',choices=['blind','controls'])
    opt=p.parse_args()
    np.random.seed(2026)
    dev=device(opt.physical)
    torch.manual_seed(2026)
    (blind if opt.stage=='blind' else controls)(opt.out,dev,opt.physical)
