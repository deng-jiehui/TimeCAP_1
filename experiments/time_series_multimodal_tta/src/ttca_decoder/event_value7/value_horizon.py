"""Test whether a measurable claim has predictive content or merely regresses the prior to the mean."""
from value_receipts import (TASKS,SEED,SEEDS,SETUP,OUT,Path,read,sha,publish,monotonic,utc,table,batch,
        phases,training,np,save_npz,source_free,linked,posterior,revision,condition,metrics,before,
        strict,absent,ArgumentParser,lru_cache,defaultdict,MIN,REG,digest,limit,BASE,SPLITS,SPEC)
from value_frontier import panel,view,BASE as STANDARD,STATS
from value_hourcard import fetch,CHANNELS,flag,MODES,NEAR,NEIGHBOR
from value_freshtrial import ARMS
from value_windowfeed import get,catalog,index as supplemental
from value_updates import note,records,reports
from value_last import CONTROL
from value_changes import inputs,fit,center
from scipy.special import softmax
import value_last,value_changes

HOME=OUT/'catalogue/horizon'
ISSUE='issue'
PULSE='pulse'
LOCAL='local'
PUBLIC='release'
GROUPS=(ISSUE,PULSE,LOCAL,PUBLIC)
SUBSETS={'index':tuple(range(len(STATS))),'count':(0,1,10,11),'proximity':(2,3,4,5,7,8,9)}
FORMS=('current','previous','constant')
STRENGTH=(.125,.25,.5)
RULES=('pool','odds','excess')
SEPARATOR=' | '


def options(t,kind):
    if kind==ISSUE:
        return [axis+SEPARATOR+name for axis in MODES for name in CHANNELS]
    if kind==PULSE:
        return [k+SEPARATOR+name for k in SUBSETS for name in ARMS if k!='count' or name=='target']
    if kind==LOCAL:return [n for n in reports(t)if n!=CONTROL]
    if kind==PUBLIC:return list(catalog(t,'releases'))
    raise KeyError(kind)


def prev(raw,stamp,clock):
    ix=np.searchsorted(clock,clock,side='left')-1
    earlier=ix.clip(min=0)
    x=np.where((ix>=0)[:,None],raw[earlier],np.nan)
    time=np.where(ix>=0,stamp[earlier],0)
    return np.stack([x,raw],1),np.column_stack((time,stamp))


@lru_cache(1200)
def content(t,stage,kind,name):
    z=batch(t,stage)
    ix=z['ix']
    if kind==PULSE:
        feature,label=name.split(SEPARATOR)
        f,labels=panel(t,stage)
        np.testing.assert_array_equal(f['ids'],z['ids'])
        j=labels.index(label)
        x=f['features'][:,j][:,SUBSETS[feature]]
        x=np.where((f['status'][:,j]=='search')[:,None],x,np.nan)
        stamp=f['time'][:,j]
        # A prior report is a different cohort here; this comparison cannot isolate an article revision.
        values,dates=prev(x,stamp,z['times'])
        schema=np.asarray([STATS[i]for i in SUBSETS[feature]])
    else:
        if kind==ISSUE:
            axis,label=name.split(SEPARATOR)
            obj=fetch(t,label,axis)
        elif kind==LOCAL:obj=records(t,name)
        elif kind==PUBLIC:obj=get(t,'releases',name)
        else:raise KeyError(kind)
        if obj is None:return None
        values=obj['values'][ix]
        dates=obj['times'][ix]
        schema=obj['terms']
        if kind==ISSUE and label not in (NEAR,NEIGHBOR):
            values,dates=prev(values[:,1],dates[:,1],z['times'])
    assert np.all(dates<=z['times'][:,None])
    ok=np.isfinite(values).any(2)&(dates>0)
    return dict(x=values,dates=dates,clocks=z['times'],id=z['ids'],end=z['end'],fields=schema,
             observed=ok,p=z['p'].mean(0))


def slice_(rows,ids):
    return {k:(v if k=='fields'else v[ids])for k,v in rows.items()}


def prior_data(t,stage,kind,name):
    deadline=limit(t,stage)
    pieces=[]
    for u in read(SETUP)['eligible']:
        if SPEC[t]['classes']!=SPEC[u]['classes']:continue
        seen=set()
        for part in (('fit',)if stage=='fit'else phases(stage)):
            assert part in ('fit','cal')
            if batch(u,part)['end'].min()>=deadline:continue
            obj=content(u,part,kind,name)
            if not obj:continue
            indices=[]
            for i in np.flatnonzero((obj['end']<deadline)&obj['observed'][:,1]):
                # One released value per clock. Repeated end-of-day archive records are not additional examples.
                stamp=int(obj['dates'][i,1]) if kind!=PULSE else int(obj['clocks'][i])
                if stamp in seen:continue
                seen.add(stamp)
                indices.append(i)
            if not indices:continue
            subset=slice_(obj,indices)
            assert np.all(subset['end']<deadline)
            subset['y']=training(u)[batch(u,part)['ix'][indices]]
            pieces.append(subset)
    if not pieces:return None
    for row in pieces:np.testing.assert_array_equal(pieces[0]['fields'],row['fields'])
    out={k:np.concatenate([r[k]for r in pieces])for k in pieces[0]if k!='fields'}
    assert len(out['id'])==len(set(out['id'])) and out['end'].max()<deadline
    if len(out['id'])<MIN:return None
    return out


def evaluate(train,test):
    # Latest and older releases share identical parameters; the constant control is their training prevalence.
    n,k=len(train['y']),train['p'].shape[-1]
    y=train['y']
    count=np.bincount(y,minlength=k)+1.
    mean=count/count.sum()
    a=linked(train,test)
    # Include class-prior smoothing as a separate, unchanged control.
    q=softmax(np.log(mean)+a['direction'],axis=-1)
    assert q.shape==(len(test['id']),2,k)
    return dict(**a,forecast=q,reference=mean)


def manifest(kind,stage):return HOME/kind/stage/'complete.json'


def contract(kind,stage):
    if kind==ISSUE:obs=[sha(flag())]
    elif kind==PULSE:obs=[sha(view(s,STANDARD))for s in SPLITS[:SPLITS.index(stage)+1]]
    elif kind==LOCAL:obs=[sha(note())]
    elif kind==PUBLIC:obs=[sha(supplemental('releases'))]
    return dict(bank=kind,part=stage,origins=sha(SETUP),reader=sha(Path(value_last.__file__)),
            estimate=sha(Path(value_changes.__file__)),code=sha(Path(__file__)),parents=obs,lambda_l2=REG,
            minimum=MIN,seeds=list(SEEDS),group='matched by ordered class definitions')


def train(kind,stage):
    start=monotonic()
    dest=manifest(kind,stage)
    cfg=contract(kind,stage)
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    tasks={}
    for t in TASKS:
        out={}
        for name in options(t,kind):
            ex=content(t,stage,kind,name)
            if not ex:continue
            x=prior_data(t,stage,kind,name)
            if not x:continue
            z=slice_(ex,slice(before(t,stage),None))
            assert x['end'].max()<z['clocks'].min()
            forecast=evaluate(x,z)
            path=dest.parent/t/(digest(name)[:14]+'.npz')
            sig=save_npz(path,**forecast,ids=z['id'],seen=z['observed'],stamps=z['dates'],clock=z['clocks'])
            out[name]=dict(signature=sig,path=path.name,n=len(x['y']),training=digest(x['id'].tolist()),
                       latest=int(x['end'].max()),earliest=int(z['clocks'].min()))
        tasks[t]=out
        print(utc(),kind,stage,t,len(out),round(monotonic()-start,1))
    publish(dest,dict(spec=cfg,tasks=tasks,seconds=monotonic()-start,utc=utc()))


@lru_cache(100)
def load(t,stage,kind):
    meta=manifest(kind,stage)
    cfg=read(meta)
    assert cfg['spec']==contract(kind,stage)
    bank={}
    for name,v in cfg['tasks'][t].items():
        path=meta.parent/t/v['path']
        assert v['latest']<v['earliest'] and v['signature']==sha(path)
        with np.load(path,allow_pickle=False)as pack:r=dict(pack)
        np.testing.assert_array_equal(r['ids'],batch(t,stage)['ids'][before(t,stage):])
        assert (r['stamps']<=r['clock'][:,None]).all()
        bank[name]=r
    return bank


def correction(z,content,rule,variant,strength,paired=True):
    ans=absent(z)
    if content is None:return ans
    np.testing.assert_array_equal(z['ids'],content['ids'])
    p=z['p']
    j=int(variant=='previous')
    ok=content['seen'].all(1)if paired else content['seen'][:,j]
    if paired:ok=ok&(content['stamps'][:,0]<content['stamps'][:,1])
    step=np.broadcast_to(ok*strength,p.shape[:2])
    if rule=='pool':
        q=content['forecast'][:,j]if variant!='constant'else content['reference']
        r=(1.-step[:,:,None])*p+step[:,:,None]*q
        q=np.where((step>0)[:,:,None],r,p)
    else:
        v=content['direction'if rule=='odds'else 'innovation'][:,j]
        if variant=='constant':v=np.zeros_like(v)
        q=condition(p,revision(p,v,1.),step)
    output=dict(p=q,pred=posterior(z,q),request=np.zeros_like(z['pred']),asked=np.ones_like(z['pred'],bool),
                observed=np.broadcast_to(ok,z['pred'].shape),step=step)
    strict(z,output)
    return output


def diagnose(kind):
    dest=HOME/kind/'analysis/complete.json'
    start=monotonic()
    spec=dict(source=sha(manifest(kind,'cal')),code=sha(Path(__file__)),priors=BASE,
          strengths=list(STRENGTH),modes=list(RULES),forms=list(FORMS))
    if dest.exists():
        assert read(dest)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    data=[];summary=[];scores=defaultdict(dict);original={}
    for t in TASKS:
        z=source_free(t,'cal',BASE)
        y=training(t)[z['ix']]
        def outcome(r):return np.array([v for k,v in metrics(z,y,r['pred'],r['p']).items()
                                      if k in ('macro_f1','auroc','brier')])
        original[t]=outcome(z)
        for name,model in load(t,'cal',kind).items():
            for action in RULES:
                for power in (STRENGTH if action=='pool'else (.5,1.)):
                    for mode in (FORMS if action=='pool'else FORMS[:2]):
                        r=correction(z,model,action,mode,power)
                        obs=outcome(r)
                        scores[name,action,power,mode][t]=obs
                        data.append(dict(task=t,source=name,action=action,scale=power,variant=mode,n=len(y),
                              seen=int(r['observed'][0].sum()),f1=obs[0],auc=obs[1],brier=obs[2],
                              gain=obs[0]-original[t][0],probability_loss=obs[2]-original[t][2]))
    for (name,action,w,mode),values in scores.items():
        means=np.mean([values.get(t,original[t])for t in TASKS],0)
        summary.append(dict(source=name,action=action,scale=w,variant=mode,f1=means[0],
                           auc=means[1],brier=means[2],delta=means[0]-np.mean(list(original.values()),0)[0]))
    summary.sort(key=lambda r:-r['f1'])
    for s in dict.fromkeys(r['source']for r in summary):
        q=[v for v in summary if v['source']==s and v['variant']=='current'][0]
        near=[v for v in summary if v['source']==s and v['action']==q['action'] and v['scale']==q['scale']]
        print(s,q['action'],q['scale'],*(v['variant']+' '+str(round(100*v['f1'],3))for v in near))
    refs={k:table(dest.parent/(k+'.csv'),v)for k,v in [('summary',summary),('tasks',data)]}
    publish(dest,dict(spec=spec,files=refs,seconds=monotonic()-start,utc=utc()))


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('group',choices=GROUPS)
    cli.add_argument('stage',choices=(*SPLITS,'diagnose'))
    a=cli.parse_args()
    if a.stage=='diagnose':diagnose(a.group)
    else:train(a.group,a.stage)
