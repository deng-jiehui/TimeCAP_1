"""Fixed protocol. No selection on these panels. Freeze all outputs before scoring."""
import argparse
from time import monotonic
from pathlib import Path
import numpy as np
import ground_data as gd
import ground_baseline as gb
from ground_reader import metadata,publish
from mass_data import dataset,OUT as PRIOR,RUNS,FIN,SRC,old_skill,table
from interval_law import run
import etf_holdout as ef
import weather_holdout as wh

ROOT=RUNS/'timecap_interval_c0.1_k32_s2022-26'
ETF=RUNS/'fnspid_interval_c0.1_k32_s2022-26'
BLOCKS=dict(weather=8,finance=3,healthcare=1)

def data(panel,dev):
    if panel=='prior':
        for scope,names in [('original',gd.DS),('archive',FIN),('fresh',FIN[:1])]:
            for ds in names:yield scope,*dataset(scope,ds,dev)
    else:
        mod=wh if panel=='cities' else ef
        for name in (wh.CITIES if panel=='cities' else ef.TICKERS):
            d,s=mod.dataset(name)
            yield panel,d,s,{panel:d.test}


def save(path,values):
    path.parent.mkdir(parents=True,exist_ok=True)
    publish(path,lambda f:np.savez_compressed(f,**values))


def train(panel,dev,physical,root):
    start=monotonic();root.mkdir(parents=True)
    code={f.name:gd.sha(f) for f in gd.HERE.glob('interval_*.py')}
    code.update({f.name:gd.sha(f) for f in gd.HERE.glob('*_holdout.py')})
    metadata(root/'protocol.json',dict(code=code,physical=physical,logical=gd.GPU[physical],seeds=gd.SEEDS,
        GPU=gb.torch.cuda.get_device_name(),blocks=BLOCKS,primary='rank vs raw and anchor, full vs static and direct',
        fit='prefix 80% of train, remaining 20% bank, k32, half prior; full uses 100% train; no selection',
        config='lbfgs 160 df5 penalty2.5 joint C0.1 rolling 64 steps64',reps=5000,prior=gd.sha(PRIOR/'lock.json')))
    if panel=='prior':old_skill(SRC,root)
    if panel=='funds':ef.stage(root/'inputs')
    if panel=='cities':metadata(root/'sources.json',{c:{str(k):v for k,v in wh.sources(c).items()} for c in wh.CITIES})
    logs=[];skills=[]
    for scope,d,s,tags in data(panel,dev):
        ds=d.ds;nc=len(d.val)//2
        assert d.ds.endswith('mortality') or (d.dates[1:]>d.dates[:-1]).all()
        models=[]
        for seed in gd.SEEDS:
            tick=monotonic();p,b,w=run(d,s,dev,seed)
            def arr(z):return {k:v.cpu().numpy() for k,v in z.items()}
            modeldir=root/'models'/scope/ds/'iter160_k32_c0.1'
            save(modeldir/f'seed{seed}.npz',arr(w))
            models.append({**arr(p),**{'p_'+k:v for k,v in arr(b).items()}})
            elapsed=monotonic()-tick
            for key,z in arr(p).items():
                logs.append(dict(scope=scope,dataset=ds,seed=seed,arm=key,seconds_all_arms=elapsed,
                                 **gd.metrics(d.val_y[:nc],z[:nc],d.k)))
        mat={k:np.stack([z[k] for z in models]) for k in models[0]}
        info=gd.skill(d.val_y[:nc],mat['direct'][0,:nc],d.k,2026)
        skills.append(dict(scope=scope,dataset=ds,**info))
        for tag,ix in tags.items():
            rows=np.searchsorted(d.q,ix);np.testing.assert_array_equal(d.q[rows],ix)
            save(root/'blind'/tag/(ds+'.npz'),dict(ids=d.ids[ix],dates=d.dates[ix],**{k:z[:,rows] for k,z in mat.items()}))
        print(scope,ds,round(monotonic()-start,2),flush=True)
    table(root/'calibration.csv',logs);table(root/'skill_numeric.csv',skills)
    metadata(root/'lock.json',dict(seconds=monotonic()-start,files={str(f.relative_to(root)):gd.sha(f) for f in root.rglob('*') if f.is_file()}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--physical',type=int,required=True,choices=gd.GPU)
    p.add_argument('--panels',nargs='+',default=['prior','funds','cities'],choices=['prior','funds','cities'])
    p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--etf',type=Path,default=ETF)
    args=p.parse_args();dev=gb.device(args.physical);np.random.seed(2026)
    for panel in args.panels:train(panel,dev,args.physical,args.etf if panel=='funds' else args.root/panel)
