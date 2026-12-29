"""Fit and seal the as-of classifier. The training process never opens a test target archive."""
import argparse
from pathlib import Path
from time import monotonic
import numpy as np
import torch
import ground_baseline as gb
from asof_inputs import load_rows,language,gd,CLEAN,RUNS,SRC
from ground_reader import metadata,publish
from guard_decode import majority
from eventcap_report import table
from asof_model import model,choose,combine,decide,update,protect,serve
from interval_fit import BLOCKS,ROOT as INTERVAL,PRIOR

OUT = RUNS/'timecap_asof_df5_k32_c0.1_h64_s2022-26'
MODES = ('main','daily','history','stale','open','direct','no_schedule')
CFG = 'df5_k32_c0.1_h64_iter160'
RAW = 'released_mortality'


def store(path,values):
    path.parent.mkdir(parents=True,exist_ok=True)
    publish(path,lambda f:np.savez_compressed(f,**values))


def plan(out,physical):
    old = gd.read(out/'preflight.json')
    assert gd.sha(out/'skill.csv')==old['skill'] and gd.sha(SRC/'bert_run/lock.json')==old['source']
    assert old['eligible']['finance_sp500'] is False
    names = ['asof_inputs','asof_health','asof_calendar','asof_model','asof_fit','mass_model',
             'mass_features','case_memory','interval_law','bias_calendar','paper_evidence','ground_score']
    prev = [CLEAN/'lock.json',CLEAN/'bert_run/lock.json',INTERVAL/'prior/lock.json',PRIOR/'lock.json',SRC/'bert_run/lock.json']
    return dict(seed=2026,seeds=gd.SEEDS,calibration='first half of val, no select search',
                registered='protected vs original, 7 individual macro F1 differences and equal7, also kappa and BA',
                protocol='author row order and separate calendar reconstruction for mortality, later finance frozen transfer',
                active=old['eligible'],pre=gd.sha(out/'preflight.json'),blocks=BLOCKS,reps=5000,
                optimizer='float64 full L-BFGS max_iter 160, C=.1, ridge 2.5 t5, 32 train cases, H=64',
                modes=MODES,extras=['protected','naive','argmax','vote','memory','hazard'],
                correction='first-half calibration only. Macro F1 improvement and nondecreasing kappa and BA. No SP500 or single-class selection.',
                model='first-hit plus local cases; location-scale with measurement mask; sign protected against calendar injection',
                files={str(p.relative_to(RUNS)):gd.sha(p) for p in prev},
                code={k:gd.sha(gd.HERE/(k+'.py')) for k in names},
                physical=physical,logical=gd.GPU[physical],gpu=torch.cuda.get_device_name())


def eligible(d,vote,allow):
    n = len(d.val)//2
    p = majority(vote[:,:n],d.k)
    stats = gd.skill(d.val_y[:n],p,d.k,2026)
    return bool(allow and stats['kappa']>0 and stats['kappa_permutation_p']<.05
                and len(set(d.val_y[:n]))==d.k),stats


def run(out,physical):
    tic = monotonic()
    np.random.seed(2026)
    torch.manual_seed(2026)
    dev = gb.device(physical)
    proto = plan(out,physical)
    metadata(out/'protocol.json',proto)
    pre,logs = [],[]
    staged = []
    for name in [*gd.DS,RAW]:
        raw = name==RAW
        ds = gd.MORT if raw else name
        d,tags,kind,x = load_rows(ds,raw)
        vote = language(d,raw)
        use,skill = eligible(d,vote,proto['active'][ds] and not raw)
        pre.append(dict(task=name,eligible=use,**skill))
        staged.append((name,d,tags,kind,x,vote,use))
        print(name, 'calibration',round(skill['kappa'],3),round(skill['balanced_accuracy'],3),
              round(skill['kappa_permutation_p'],4),use,flush=True)
    table(out/'base.csv',pre)
    for name,d,tags,kind,fields,vote,use in staged:
        folder = out/'models'/name/CFG
        t0 = monotonic()
        m,nc = len(d.tr),len(d.val)//2
        idx = d.q
        np.testing.assert_array_equal(idx,np.arange(m,len(d.x)))
        store(out/'encoded'/(name+'.npz'),dict(**fields,ids=d.ids,dates=d.dates,vote=vote))
        def tensor(a,dt=torch.double):
            return torch.as_tensor(a,dtype=dt,device=dev)
        x = {k:tensor(v) for k,v in fields.items()}
        a,y,v = tensor(d.actual),tensor(d.train_y,torch.long),tensor(vote,torch.long)
        cal = d.val_y[:nc]
        def cpu(t):
            return t.detach().cpu().numpy()
        item,params,runtimes = [],[],[]
        for i,seed in enumerate(gd.SEEDS):
            t1 = monotonic()
            outputs = {}
            for mode in MODES:
                if mode=='no_schedule' and kind!='synchronous':
                    outputs[mode] = outputs['main']
                    continue
                weights = {}
                outputs[mode] = model(kind,x,m,seed,mode,weights,y,a)
                store(folder/f'{mode}_{seed}.npz',{k:cpu(t) for k,t in weights.items()})
                if mode=='main':
                    params.append(weights)
            runtimes.append(monotonic()-t1)
            item.append(outputs)
        rain = kind=='occurrence'
        weight,curve = choose([o['main'] for o in item],cal,nc) if rain and use else (0.,[])
        if rain:
            for o in item:
                o['memory'],o['hazard'] = o['main']
                for key,pair in o.items():
                    if isinstance(pair,tuple):
                        o[key] = combine(pair,weight)
        else:
            for o in item:
                o['memory'] = o['hazard'] = o['main']
        p = {k:torch.stack([o[k] for o in item]) for k in item[0]}
        dec = {k:torch.stack([decide(kind,pp,nc) for pp in ps]) for k,ps in p.items()}
        base = p['main']
        margin,gate = protect(base,dec['main'],v,use,cal,nc)
        dec.update(protected=update(base,dec['main'],v,margin),vote=v,argmax=base.argmax(2),
                   naive=(base+F_one(v,d.k)).argmax(2))
        for arm,probs in p.items():
            assert probs.min()>=0 and torch.isfinite(probs).all()
            torch.testing.assert_close(probs.sum(-1),torch.ones_like(probs[:,:,0]),atol=1e-7,rtol=0)
        for i,seed in enumerate(gd.SEEDS):
            for arm,pr in dec.items():
                logs.append(dict(task=name,seed=seed,arm=arm,seconds_all_arms=runtimes[i],
                                 **gd.metrics(cal,cpu(pr[i,:nc]),d.k)))
            # Prefix reconstruction with neither future observations nor outcome parameters.
            stop = len(d.val)+1
            prob,label = serve(kind,{k:a[:m+stop] for k,a in x.items()},m,nc,params[i],v[i,:stop],weight,margin)
            torch.testing.assert_close(prob,base[i,:stop])
            torch.testing.assert_close(label,dec['protected'][i,:stop])
        for tag,ix in tags.items():
            pos = ix-m
            data = {k:cpu(r)[:,pos] for k,r in dec.items()}
            data.update({'p_'+k:cpu(r)[:,pos] for k,r in p.items()})
            store(out/'blind'/tag/(name+'.npz'),dict(ids=d.ids[ix],dates=d.dates[ix],**data))
        metadata(folder/'params.json',dict(task=name,kind=kind,train=m,ncal=nc,nval=len(d.val),k=d.k,
            weight=weight,curve=curve,margin=margin,gate=gate,eligible=use,seconds=monotonic()-t0,
            interval=[str(d.dates[i]) for i in [0,d.tr[-1],d.val[0],d.val[-1],d.test[0],d.test[-1]]]))
        print(name,kind,'w',weight,'margin',margin,'sec',round(monotonic()-t0,2),flush=True)
    table(out/'calibration.csv',logs)
    metadata(out/'lock.json',dict(seconds=monotonic()-tic,
        files={str(f.relative_to(out)):gd.sha(f) for f in out.rglob('*') if f.is_file()}))


def F_one(v,k):
    return torch.nn.functional.one_hot(v,k).double()


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--physical',type=int,choices=gd.GPU,required=True)
    args = p.parse_args()
    run(args.out,args.physical)
