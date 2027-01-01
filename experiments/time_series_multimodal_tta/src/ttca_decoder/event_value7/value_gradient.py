"""Training-only information probe. Include a no-event covariate control and intervention on release values.

The union has no claim to a one-search budget. Save the exact trees to audit inputs at any later point.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_partition import (FOLDER,DESCRIPTOR,MEASURE,AXES,SMOOTH,EPS,CAP,MEAN,
             MARGINAL,MINIMUM,matrix,partitions,proportions,move,load,mark as indexed,signal,inventory)
from value_assimilate import limit
from value_repoll import INCUMBENTS,benchmark
from value_check import brier
from scipy.special import expit,logit,softmax,ndtr
from value_backcast import delivery,moved
import value_partition,value_repoll
from value_spine import load as support,stamp as native
from value_data import CACHE
from scipy.spatial.distance import cdist
import sys
EXT=CACHE/'cpu/lgb-4.6.0'
if EXT.is_dir():sys.path.insert(0,str(EXT))
import lightgbm as gb
import value_spine

ROOT=FOLDER/'boosted'
ARGS=dict(objective='multiclass',metric='multi_logloss',learning_rate=.065,num_leaves=6,max_depth=3,
          min_data_in_leaf=12,min_sum_hessian_in_leaf=1.,lambda_l2=6.,max_bin=32,bagging_fraction=.8,
          bagging_freq=1,feature_fraction=.25,verbosity=-1,boost_from_average=False,
          deterministic=True,force_col_wise=True,num_threads=1,device_type='cpu')
PREFIX_CHECKED='eabbc4f4ea0a34339a7200b8ac99c3d9150cae341fd91feb42b9245da1e9a4e9'
ROUNDS=48
STRIDE=16
SHOW=('prior','regular','text','numbers','combined','joint')
PRINTED=(DESCRIPTOR,'publisher words')
MOMENTS=('original','previous','zero','average')
FIRST='fit'
PHASES=(FIRST,'cal','review')
EPSILON=1.e-6
NORMAL=8.
TARGET='combined'


def matrix_(t,s):
    h,z=history(t,s)
    meta,d=load(t,s)
    np.testing.assert_equal(d['at'],h['ix'])
    n=len(h['ix'])
    x=np.where(d['visible'],d['raw'],np.nan)
    old=np.where(d['was']&d['visible'][n:],d['previous_raw'],np.nan)
    null=np.where(d['visible'][n:],0.,np.nan)
    prior=np.vstack((h['context'],controls(z)))[:,1:]
    regular=support(t,s)
    index=np.r_[h['ix'],z['ix']]
    y=np.column_stack([regular['x'].mean(0)[index],regular['cuts'][index]])
    assert np.all(h['end']<min(z['times']))
    assert np.array_equal(d['ids'],z['ids'])
    return h,z,dict(meta=meta,x=x,old=old,null=null,prior=prior,regular=y)


def filter_(x,n):
    source=x[:n];good=np.isfinite(source).sum(0)>=MINIMUM
    count=np.nansum(source[:,good]**2,0)
    ok=good.copy();ok[good]=count>EPSILON
    cols=np.flatnonzero(ok)
    # Preserve distinctions between service identities even when past numerical values were identical.
    return cols


def assemble(d,n,group):
    ctx=d['prior']
    if group in ('regular','joint'):ctx=np.column_stack((ctx,d['regular']))
    text=np.array([v['kind']in PRINTED for v in d['meta']])
    use={'prior':False,'regular':False,'text':text,'numbers':~text,'combined':True,'joint':True}[group]
    js=filter_(d['x'],n)
    js=js[np.broadcast_to(use,text.shape)[js]]
    mat=np.column_stack((ctx,d['x'][:,js]))
    m=mat.shape[1]-len(js)
    old=np.column_stack([ctx[n:],d['old'][:,js]])
    zero=np.column_stack([ctx[n:],d['null'][:,js]])
    return dict(all_=mat,past=old,zero=zero,ids=js,start=m)


def logbase(p):
    x=np.log(p.clip(EPSILON,1.))
    return x-x.mean(-1,keepdims=True)


def parameters(k,seed):
    return dict(ARGS,num_class=k,seed=seed,bagging_seed=seed,feature_fraction_seed=seed,data_random_seed=seed)


def build_(x,y,p,seed,bundle):
    assert len(y)==len(p)==len(x)
    cfg=parameters(p.shape[1],seed)|dict(enable_bundle=bundle)
    init=logbase(p)
    source=gb.Dataset(x,label=y,init_score=init,params=cfg,free_raw_data=False)
    model=gb.train(cfg,source,num_boost_round=ROUNDS,keep_training_booster=True)
    learned=model.predict(x,raw_score=True,num_threads=1)
    correct=model._Booster__inner_predict(0).reshape(p.shape,order='F')
    return model,softmax(learned+init,-1),correct


def train(x,y,p,seed):
    # Exclusive feature bundling can change the partition of sparse fields in replay.
    # Recover ONLY if exact replay of the fit failed, before calculating any forward forecast.
    model,q,check=build_(x,y,p,seed,True)
    if not np.allclose(q,check,atol=1.e-6,rtol=1.e-5):
        print(utc(),'fit replay mismatch, disable bundling',seed,len(x),x.shape[1],
              float(abs(q-check).max()))
        model,q,check=build_(x,y,p,seed,False)
    np.testing.assert_allclose(q,check,atol=1.e-6,rtol=1.e-5)
    return model


def donors(h,z):
    c=controls(z)
    # Conditional empirical replacement, same current prior and no current publication content.
    d=cdist(c,h['context'],'sqeuclidean')
    return np.argsort(d,axis=1,kind='stable')[:,:min(STRIDE,len(d[0]))]


def forward(x,n,selected,model):
    m=x['start'];a=x['all_'];new=a[n:]
    def guess(v):return model.predict(v,raw_score=True,num_threads=1)
    issued=guess(new)
    support_=model.feature_importance('split')
    used=np.flatnonzero(support_[m:])
    if not len(used):return np.stack([issued]*len(MOMENTS)),support_
    # Model-unused columns can be left in place for the replacement.
    inputs=np.repeat(new,len(selected[0]),axis=0)
    ids=m+used
    inputs[:,ids]=a[selected.ravel()[:,None],ids[None]]
    mean=guess(inputs).reshape(len(new),len(selected[0]),-1).mean(1)
    return np.stack([issued,guess(x['past']),guess(x['zero']),mean]),support_


def folder(s):
    return ROOT/('leaves-'+str(ARGS['num_leaves'])+'_lr-'+str(ARGS['learning_rate'])+'_trees-'+str(ROUNDS))/s


def file_(t,s,g,seed):
    return folder(s)/('s'+str(seed))/(t+'_'+g+'.txt')


def save_one(t,s,h,z,d,g):
    n=len(h['ix']);x=assemble(d,n,g)
    selected=donors(h,z)
    estimates=[];used=[];manifest=[]
    for k in SEEDS:
        tic=monotonic()
        f=file_(t,s,g,k);p=f.with_suffix('.json');f.parent.mkdir(parents=True,exist_ok=True)
        mark=digest([settings(s),t,g,k,h['ix'].tolist(),x['ids'].tolist()])
        if not f.exists():
            assert not p.exists()
            model=train(x['all_'][:n],h['y'],h['p'],k)
            tmp=f.with_suffix('.writing')
            assert not tmp.exists()
            model.save_model(str(tmp))
            tmp.rename(f)
        if not p.exists():publish(p,dict(config=mark,sha=sha(f),utc=utc(),seconds=monotonic()-tic))
        # The first verified files predate the recovery path. Their validation, input and estimator did not change.
        old=digest([settings(s)|dict(script=PREFIX_CHECKED),t,g,k,h['ix'].tolist(),x['ids'].tolist()])
        doc=read(p);assert doc['config']in (mark,old)and doc['sha']==sha(f)
        model=gb.Booster(model_file=str(f))
        q,importance=forward(x,n,selected,model)
        assert np.isfinite(q).all()
        estimates.append(q);used.append(importance[x['start']:])
        manifest.append(sha(p))
    return dict(estimate=np.stack(estimates),usage=np.stack(used),ids=x['ids']),manifest


def settings(s):
    return dict(script=sha(Path(__file__)),args=ARGS,trees=ROUNDS,stage=s,donors=STRIDE,
        historical=sha(indexed(s)),embedding=sha(native(s)),prior=sha(STAMP),
        groups=list(SHOW),edits=list(MOMENTS),library=gb.__version__,seed=SEED,seeds=list(SEEDS),
        helpers=[sha(Path(m.__file__))for m in (value_spine,value_assimilate,value_partition)])


def mark_(s):return folder(s)/'complete.json'


def save(t,s,cfg):
    h,z,d=matrix_(t,s)
    q={};meta={}
    for g in SHOW:
        result_,models=save_one(t,s,h,z,d,g)
        q.update({g+'_'+k:v for k,v in result_.items()})
        meta[g]=models
    f=folder(s)/(t+'.npz')
    if not f.exists():save_npz(f,ids=z['ids'],**q)
    else:
        with np.load(f,allow_pickle=False)as r:
            for k,v in q.items():np.testing.assert_equal(r[k],v)
    publish(f.with_suffix('.json'),dict(cfg=cfg,models=meta,hash=sha(f),utc=utc()))


@lru_cache(12)
def forecasts_(t,s):
    d=read(mark_(s));f=folder(s)/(t+'.json')
    assert d['cfg']==settings(s)and sha(f)==d['files'][t]
    m=read(f);q=f.with_suffix('.npz')
    assert sha(q)==m['hash']and m['cfg']==d['cfg']
    for g,r in m['models'].items():
        for seed,signed in zip(SEEDS,r,strict=True):
            file=file_(t,s,g,seed);j=file.with_suffix('.json')
            assert sha(j)==signed and read(j)['sha']==sha(file)
    with np.load(q,allow_pickle=False)as v:result_=dict(v)
    np.testing.assert_equal(state(t,s)['ids'],result_['ids'])
    return result_


def run(s):
    assert gb.__version__=='4.6.0'
    now=monotonic()
    f=mark_(s);params=settings(s)
    if f.exists():
        for t in informative():forecasts_(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in sorted(informative()):
        log=folder(s)/(t+'.json')
        if not log.exists():save(t,s,params)
        assert read(log)['cfg']==params
        files[t]=sha(log)
        print(utc(),s,t,round(monotonic()-now,2))
    publish(f,dict(files=files,cfg=params,utc=utc(),seconds=monotonic()-now))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',nargs='+',choices=PHASES)
    for s in p.parse_args().stage:run(s)
