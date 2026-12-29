"""Refit the old, domain-specific Q on the same cohort. It never supplies input to the new system."""
from argparse import ArgumentParser
import numpy as np
import torch
from paper_common import Path, DEFAULT, MT, H, TASKS, SEEDS, GT, sha, stamp, read, write, seed_all, bundle, monotonic
from paper_inputs import build, present, load
from paper_release import prepared
from decision import rolling


def tensor(a):
    return torch.as_tensor(a,dtype=torch.double)


def view(out,t,early):
    from ev_stage import CACHE, select
    from dist_data import train_weather
    from origin7_inputs import vector
    from origin7_controls import old_inputs
    import streams
    d=load(t,out,early)
    z,log=build(d)
    menu,age=present(d,z,log)
    for key,val in zip(d.names,d.tools):
        np.testing.assert_array_equal(menu[key],val)
    np.testing.assert_array_equal(d.age,age)
    d.tr=np.arange(d.m)
    d.target=d.y
    d.y=torch.as_tensor(d.target,dtype=torch.long)
    if d.group=='weather':
        z['field_masked']=vector(H,d,'issue')['masked'].numpy()
        d.rain=tensor(train_weather(d))
        d.views={}
        index=torch.arange(d.n)-torch.tensor(age)
        for key,v in z.items():
            if key.startswith('field_'):
                default=0 if key in ('field_zones','field_masked','field_aviation') else float('nan')
                d.views[key]=select(tensor(v),index,default)
        d.missing=~(d.views['field_global'][...,2].isfinite().any(-1).any(-1) |
                    d.views['field_local'][...,2].isfinite().any(-1).any(-1))
    else:
        if d.group=='finance':
            # This comparison intentionally keeps the old target-specific financial fields.
            z.update(streams.market(CACHE,d)[0])
            d.kind,d.fields,d.actual=old_inputs(d)
            d.missing=d.fields['sessions']<=0 if d.delayed else torch.zeros(d.n,dtype=torch.bool)
        else:
            step=np.diff(d.dates[:d.m+1].astype('datetime64[D]')).astype(int)//7
            actual=d.x[np.arange(1,d.m+1),-step,3]
            d.actual=tensor(actual-(7.84 if t==MT else 6.26))
            d.missing=torch.zeros(d.n,dtype=torch.bool)
        d.views={k:tensor(v) for k,v in z.items()}
    d.views['history']=tensor(d.words)
    return d


def distributions(part,seeds):
    from dist_model import fit, rain_fit, scalar_fit
    from dist_features import weather_panel, measure_design
    from ev_features import construct
    from ev_isolated import objective_inputs, history
    from ev_coupled import design
    weather=part[0].group=='weather'
    x=weather_panel(part,True) if weather else measure_design(part[0],True)
    dim,obj,forecast=(rain_fit if weather else scalar_fit)(x,'coarse')
    if weather:
        prior=construct(part,True)
        shared=objective_inputs(prior)
        blocks=design(prior,part,'paired')[0][0]
    times=[]
    all_q=[]
    state={}
    for seed in seeds:
        tick=monotonic()
        w,info=fit(dim,obj,part[0].device,seed)
        q,_=forecast(w)
        state['coarse_'+str(seed)]=w.numpy()
        if weather:
            (h,_),_,w0,pre=history(shared,blocks,'paired',seed)
            q=torch.where(torch.cat([d.missing for d in part])[:,None],h,q)
            state['prior_'+str(seed)]=w0.numpy()
            info['fallback']=pre
        elif part[0].missing.any():
            assert (q[part[0].missing,1]==1).all()
        assert q.isfinite().all() and (q>=0).all()
        torch.testing.assert_close(q.sum(-1),torch.ones_like(q[:,0]))
        times.append(dict(seed=seed,seconds=monotonic()-tick,**info))
        all_q.append(q)
    p=torch.stack(all_q).split([d.n for d in part],dim=1)
    return {d.ds:v.numpy() for d,v in zip(part,p)},state,times


def run(out,early=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed_all()
    if not early:
        assert (out/'design.json').exists()
    root=out/('domain_early' if early else 'domain')
    root.mkdir(exist_ok=True)
    groups=[TASKS[:3],*[(t,) for t in TASKS[3:]]]
    for group in groups:
        tag='cities' if len(group)>1 else group[0]
        tracks=('local',) if early else ('local','public')
        if all((root/mode/(tag+'.json')).exists() for mode in tracks):
            continue
        panel=[view(out,t,early) for t in group]
        for mode in tracks:
            begin=monotonic()
            folder=root/mode
            seeds=SEEDS if mode=='local' else GT
            record=folder/(tag+'.json')
            if record.exists():
                continue
            if mode=='public':
                for d in panel:
                    d.views['history']=tensor(prepared(d.ds,out,True).words)
            outputs,params,training=distributions(panel,seeds)
            pack=folder/'coarse_h64_df5_reg10_lbfgs160'/(tag+'.npz')
            files={pack.relative_to(folder).as_posix():bundle(pack,**params)}
            for d in panel:
                p=outputs[d.ds]
                c=d.m if early else d.c
                pred=np.stack([rolling(v[c:],v[max(0,c-64):c],64) for v in p])
                f=folder/(d.ds+'.npz')
                files[f.name]=bundle(f,ids=d.ids[c:],dates=d.dates[c:],p=p[:,c:],seeds=seeds,roll=pred,
                                     missing=d.missing[c:].numpy())
            write(record,dict(utc=stamp(),code=sha(Path(__file__)),seeds=seeds,fit=training,files=files,
                 seconds=monotonic()-begin,variant='coarse with frozen-history fallback, forecast only'))
            print(tag,mode,'forecast only',len(seeds),'fits',round(monotonic()-begin,1),flush=True)
    write(root/'index.json',dict(time=stamp(),artifacts={str(f.relative_to(root)):sha(f)
           for f in sorted(root.rglob('*')) if f.is_file()}))


def recorded(out,track,d):
    root=out/'domain'
    folder='local' if track=='local' else 'public'
    f=root/folder/(d.ds+'.npz')
    assert read(root/'index.json')['artifacts'][str(f.relative_to(root))]==sha(f)
    with np.load(f) as z:
        np.testing.assert_array_equal(z['dates'],d.dates[d.c:])
        np.testing.assert_array_equal(z['ids'],d.ids[d.c:])
        np.testing.assert_array_equal(z['seeds'],SEEDS if track=='local' else GT)
        return z['p'],z['roll']


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--early',action='store_true')
    a=p.parse_args()
    run(a.out,a.early)
