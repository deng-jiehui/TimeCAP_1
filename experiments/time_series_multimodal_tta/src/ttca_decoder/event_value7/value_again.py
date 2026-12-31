"""A no-query second reading of the actual fixed information, including times with no prior messages."""
from value_changes import (domain,fit,inputs,center,SEED,SEEDS,SETUP,TASKS,OUT,np,prior,condition,
             batch,training,revision,posterior,monotonic,read,sha,publish,Path,ArgumentParser,
             phases,utc,save_npz,absent,REG,MIN,EPS,lru_cache,defaultdict)
from value_data import data,table,fixed,digest
from value_check import metrics,brier
from value_trials import freeze,review_calibration
from value_updates import NAMES,REGIONS
from value_schemas import basis
import registry
import value_changes

ROOT=OUT/'catalogue/without_search'
OPTIONS=('first','second','pair')
DIRECT=('direction','conditional','surprise')
POWERS=(1.,1.5)
SCALE=(.5,1.,2.)


def kind(field):
    for name in ('GFS 18Z station outlook','NAM 12Z regional outlook'):
        if field.endswith(name):return name
    return field


@lru_cache(None)
def initial(t):
    z=data(t)
    feeds,clocks,days=registry.library(False)
    x=tuple(fixed(t))
    assert x==tuple(z['fields'])
    values=[]
    for j,key in enumerate(x):
        f=next(k for k in feeds if k.name==key)
        a,v=registry.align(f,z['times'],days[t][:len(z['ids'])])
        assert (v<=z['times']).all()
        np.testing.assert_array_equal(v,z['observed'][:,j])
        values.append(a)
    visible=(z['observed']>0).all(1)
    arrays=[values[0],values[1],np.column_stack(values)]
    return {tag:(np.where(visible[:,None],d,np.nan),tuple(kind(key) for key in members))for tag,d,members in
            zip(OPTIONS,arrays,[(x[0],),(x[1],),x],strict=True)}


def learn(t,stage,opt):
    z=batch(t,stage)
    limit=z['times'].min()
    all_inputs,names=initial(t)[opt]
    query=all_inputs[z['ix']]
    x=[];p=[];y=[];ids=[]
    for u in domain(t,stage):
        features,source=initial(u)[opt]
        if names!=source:continue
        seen=set()
        for part in phases(stage):
            a=batch(u,part)
            ix=np.flatnonzero(a['end']<limit)
            real=features[a['ix'][ix]]
            take=[]
            for index,row in zip(ix,real,strict=True):
                stamp=a['times'][index]
                if stamp in seen or not np.isfinite(row).any():continue
                seen.add(stamp)
                take.append(index)
            if not take:continue
            assert a['end'][take].max()<limit
            x.append(features[a['ix'][take]])
            p.append(a['p'][:,take].mean(0))
            y.append(training(u)[a['ix'][take]])
            ids.extend(a['ids'][take].tolist())
    x,p,y=map(np.concatenate,(x,p,y))
    def pair(v):return np.stack((v,v),axis=1)
    h,w=inputs(pair(x),pair(query),'new')
    k=p.shape[1]
    flat=np.bincount(y,minlength=k)+1.
    flat=np.broadcast_to(flat/flat.sum(),p.shape)
    direct=fit(h,y,flat,REG)
    cond=fit(h,y,p,REG)
    expected=basis(p)
    regression=np.linalg.solve(expected.T@expected+np.diag([0.]+[2.]*(expected.shape[1]-1)),expected.T@h@cond)
    delta=w@cond
    estimates=dict(direction=center(w@direct),conditional=center(delta),
         surprise=center(delta-basis(z['p'].mean(0))@regression))
    for v in estimates.values():v[~np.isfinite(query).any(1)]=0.
    return estimates,dict(known=list(names),examples=len(y),ids=digest(ids),fields=x.shape[1])


def path(stage):return ROOT/stage/'complete.json'


def run(stage):
    file=path(stage)
    start=monotonic()
    cfg=dict(code=sha(Path(__file__)),estimator=sha(Path(value_changes.__file__)),setup=sha(SETUP),
          registry=sha(Path(registry.__file__)),l2=REG,stage=stage,seeds=list(SEEDS))
    if file.exists():
        assert read(file)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    files={};logs={}
    for t in TASKS:
        package=dict(ids=batch(t,stage)['ids'])
        logs[t]={}
        for item in OPTIONS:
            est,meta=learn(t,stage,item)
            logs[t][item]=meta
            for k,v in est.items():package[item+'_'+k]=v
        p=file.parent/(t+'.npz')
        if p.exists():
            with np.load(p,allow_pickle=False)as f:
                for k,v in package.items():np.testing.assert_array_equal(f[k],v)
            files[t]=sha(p)
        else:files[t]=save_npz(p,**package)
    publish(file,dict(spec=cfg,files=files,logs=logs,seconds=monotonic()-start,utc=utc()))


@lru_cache(None)
def estimates(t,stage):
    p=path(stage).parent/(t+'.npz')
    assert sha(p)==read(path(stage))['files'][t]
    with np.load(p,allow_pickle=False)as f:
        np.testing.assert_array_equal(f['ids'],batch(t,stage)['ids'])
        return {k:f[k]for k in f.files if k!='ids'}


def regular(t,stage,opt,g,rate):
    z=batch(t,stage)
    if opt=='none':return prior(z,g)
    a=prior(z,g)
    change=revision(a['p'],estimates(t,stage)[opt],rate)
    q=condition(a['p'],change)
    return dict(z,p=q,pred=posterior(z,q))


def summary():
    start=monotonic()
    target=ROOT/'screen.json'
    spec=dict(estimate=sha(path('cal')),rate=list(SCALE),scale=list(POWERS))
    if target.exists():
        assert read(target)['spec']==spec
        return
    rows=[];ledger=defaultdict(list)
    for t in TASKS:
        y=training(t)[batch(t,'cal')['ix']]
        for g in POWERS:
            for name in ('none',*estimates(t,'cal')):
                for rate in ((0.,)if name=='none'else SCALE):
                    a=regular(t,'cal',name,g,rate)
                    s=metrics(a,y,a['pred'],a['p'])
                    rows.append(dict(task=t,style=name,power=g,weight=rate,**s))
                    ledger[name,g,rate].append([s[k]for k in ('macro_f1','auroc','brier')])
    scores=[]
    for (k,g,r),cases in ledger.items():
        score=np.mean(cases,0)
        scores.append(dict(style=k,power=g,weight=r,f1=score[0],auc=score[1],brier=score[2]))
    scores.sort(key=lambda s:(-s['f1'],-s['auc']))
    for name in dict.fromkeys(r['style'] for r in scores):
        x=next(v for v in scores if v['style']==name)
        print(name,x['power'],x['weight'],*(round(x[k]*100,3)for k in ('f1','auc','brier')))
    files={k:table(ROOT/(k+'.csv'),v)for k,v in [('tasks',rows),('grid',scores)]}
    publish(target,dict(spec=spec,files=files,seconds=monotonic()-start,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    stage=p.parse_args().stage
    run(stage)
    if stage=='cal':summary()
