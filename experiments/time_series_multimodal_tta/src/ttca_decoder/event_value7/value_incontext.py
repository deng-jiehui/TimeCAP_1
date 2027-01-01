"""Audit the frozen nonlinear evidence reader on forecasting-state inputs before processing external documents."""
from value_data import (OUT,TASKS,SEEDS,SEED,SETUP,Path,sha,read,publish,table,digest,training,data,stats,
        vote,permutation,monotonic,utc,ArgumentParser,np,lru_cache,save_npz)
from value_panel import posterior
from value_check import metrics
from value_unite import joint,BASE
from value_lens import previous
from value_repeatable import lead
from value_spine import load,stamp as support
from value_writer import hardware
from value_ground import parent
from value_widen import store
from fetch_weights import CHECKSUM
from importlib.metadata import version
from contextlib import ExitStack
from fcntl import flock,LOCK_EX,LOCK_NB
import foundation
import random

HOME=BASE/'tabular'
STAGES=('fit','cal','review')
COUNT=foundation.N_ESTIMATORS
SIZE=256
CARD='cuda:0'
DTYPE=np.float32


def start(physical):
    # On ustc physical RTX 3090 0 and 1 appear under CUDA_VISIBLE_DEVICES=2 and =3 respectively.
    info=hardware(physical)
    import torch
    torch.set_num_threads(1);torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==info['name']
    uid=getattr(torch.cuda.get_device_properties(0),'uuid',None)
    assert not uid or str(uid).removeprefix('GPU-')==info['uuid'].removeprefix('GPU-')
    assert info['name'].endswith('RTX 3090') and info['logical']==(2,3)[physical]
    assert foundation.SEEDS==SEEDS and COUNT==4 and version('tabicl')=='2.2.1'
    foundation.verify()
    print(utc(),'checked before loading tabular weights',info)
    return info


def context(x,y,seed):
    x=x.astype(DTYPE)
    assert np.isfinite(x).all()
    return foundation.context(x,y,seed,CARD)


def predict_one(model,x,singles=False):
    x=x.astype(DTYPE)
    assert np.isfinite(x).all() and len(x)
    all_=[]
    for i in range(0,len(x),SIZE):
        values=model.predict_proba(x[i:i+SIZE]).astype(float)
        assert (values>=0).all() and np.isfinite(values).all()
        all_.append(values/values.sum(-1,keepdims=True))
    p=np.concatenate(all_)
    if singles:
        one=model.predict_proba(x[:1])
        np.testing.assert_allclose(p[:1],one,atol=2.e-5,rtol=2.e-5)
    return p


def predict(x,y,u,singles=False):
    return np.stack([predict_one(context(x,y,s),u,singles)for s in SEEDS])


def state(t):
    z=data(t)
    p=z['p'].mean(0)
    slope=z['slope'].mean(0)
    off=z['off'].mean(0)
    # Keep controls invariant. No article timestamp, eligibility, or query result enters this representation.
    return np.column_stack((p,slope*64.,off*64.,lead(z)))


def rows(t,stage):
    z=joint(t,stage)[0]
    past=np.concatenate([joint(t,s)[0]['ix']for s in previous(stage)])
    past=past[data(t)['end'][past]<z['times'].min()]
    assert max(past)<min(z['ix']) and data(t)['end'][past].max()<z['times'].min()
    return z,past


def stamp(stage):return HOME/'precheck'/stage/'complete.json'


def spec(stage):
    return dict(inputs=sha(SETUP),articles=[sha(parent(s))for s in previous(stage)+(stage,)],model=CHECKSUM,
         script=sha(Path(__file__)),runtime=sha(Path(foundation.__file__)),estimators=COUNT,
         tabicl=version('tabicl'),batch=SIZE,seeds=list(SEEDS),seed=SEED)


def summary(z,t,q):
    y=training(t)[z['ix']]
    pred=posterior(z,q)
    values=metrics(z,y,pred,q)
    k=q.shape[-1]
    consensus=vote(pred,k)
    skill=permutation(y,consensus,k)
    point=stats(y,consensus[None],q.mean(0)[None])[0]
    return dict(task=t,n=len(y),kappa=float(point[1]),balanced_accuracy=float(point[2]),
          macro_f1=float(values['macro_f1']),auroc=float(values['auroc']),
          eligible=bool(skill['role']=='informative'and point[1]>0),**skill)


def run(physical,stages):
    assert not (OUT/'frozen.json').exists()
    HOME.mkdir(parents=True,exist_ok=True)
    device=None
    with (HOME/'context.lock').open('a+')as fp:
        flock(fp,LOCK_EX|LOCK_NB)
        for stage in stages:
            now=monotonic()
            f=stamp(stage);cfg=spec(stage)
            if f.exists():
                for t in TASKS:readout(t,stage)
                continue
            if stage!='fit':assert stamp('fit').is_file()
            info={};scores=[]
            for t in TASKS:
                q=f.parent/(t+'.npz');log=q.with_suffix('.json')
                if not log.exists():
                    z,ids=rows(t,stage)
                    x=state(t)
                    y=training(t)[ids]
                    assert set(y)==set(range(z['p'].shape[-1]))
                    if device is None:device=start(physical)
                    p=predict(x[ids],y,x[z['ix']],stage=='fit')
                    file=store(q,dict(ids=z['ids'],p=p))
                    s=summary(z,t,p)if stage=='fit'else {}
                    publish(log,dict(spec=cfg,sha=file,n=len(y),device=device,screen=s))
                r=read(log)
                assert r['spec']==cfg and sha(q)==r['sha']
                info[t]=sha(log)
                if stage=='fit':
                    scores.append(r['screen'])
                    v=scores[-1]
                    print(t,*(v[f]for f in ('kappa','balanced_accuracy','permutation_p','eligible')))
                else:print(stage,t,round(monotonic()-now,2))
            flag=table(f.parent/'preflight.csv',scores)if scores else None
            if scores:print(utc(),'precheck completed',round(monotonic()-now,1))
            publish(f,dict(spec=cfg,tasks=info,screen=flag,eligible=[r['task']for r in scores if r['eligible']],
                     utc=utc(),seconds=monotonic()-now))


@lru_cache(21)
def readout(t,stage):
    f=stamp(stage);b=read(f)
    q=f.parent/(t+'.npz');log=q.with_suffix('.json')
    assert b['spec']==spec(stage) and sha(log)==b['tasks'][t] and sha(q)==read(log)['sha']
    z=joint(t,stage)[0]
    with np.load(q,allow_pickle=False)as d:
        np.testing.assert_array_equal(d['ids'],z['ids'])
        return d['p']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=STAGES)
    p.add_argument('--physical',type=int,choices=(0,1),required=True)
    a=p.parse_args()
    run(a.physical,a.stages)
