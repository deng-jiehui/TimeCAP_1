"""One immutable prediction artifact per task. Only the calibration command opens training outcomes."""
from value_data import (OUT,Path,TASKS,SEEDS,sha,publish,save_npz,table,read,monotonic,utc,
                         training,np,defaultdict,stats,vote,lru_cache,digest)
from value_panel import marker,batch,posterior
from value_check import metrics,effects

FIELDS=('p','pred','request','observed','asked','step')
SIDES=('ids','ix','dates','times')
WHERE=OUT/'trials'


def absent(z):
    return dict(p=z['p'],pred=z['pred'],asked=np.zeros_like(z['pred'],bool),
                request=np.full_like(z['pred'],-1),observed=np.zeros_like(z['pred'],bool),
                step=np.zeros_like(z['pred'],float))


def validate(z,item):
    p=item['p']
    a=item['pred']
    assert np.isfinite(p).all() and np.min(p)>=0 and p.shape==z['p'].shape
    np.testing.assert_allclose(p.sum(-1),1.,atol=1.e-7)
    np.testing.assert_array_equal(posterior(z,p),a)
    obs=item['observed']
    req=item['request']>=0
    ask=item['asked']
    step=item['step']
    assert not np.any(obs&~req) and not np.any(req&~ask)
    assert (step>=0).all() and np.isfinite(step).all()


def strict(z,item):
    validate(z,item)
    keep=item['step']==0.
    assert not np.any(~keep & ~item['observed'])
    assert np.array_equal(item['p'][keep],z['p'][keep])
    assert np.array_equal(item['pred'][keep],z['pred'][keep])


def mark(name,stage):return WHERE/name/stage/'complete.json'


def freeze(name,stage,source,function,restrict=True):
    assert stage in ('cal','review')
    tick=monotonic()
    note=mark(name,stage)
    spec=dict(inputs=sha(marker(stage)),experiment=name,stage=stage,source=source,
              recorder=sha(Path(__file__)),seeds=list(SEEDS),strict=restrict)
    if note.exists():
        assert read(note)['spec']==spec
        for t in TASKS:result(name,t,stage)
        return
    assert not (OUT/'frozen.json').exists()
    tasks={};arms=None
    for t in TASKS:
        dest=note.parent/(t+'.npz')
        flag=dest.with_suffix('.json')
        if flag.exists():
            done=read(flag)
            assert done['spec']==spec and done['digest']==sha(dest)
            labels=done['arms']
        else:
            z=batch(t,stage)
            suite=function(t,stage)
            labels=list(suite)
            assert len(labels)>0
            for method,item in suite.items():
                (strict if restrict else validate)(z,item)
            pack=dict(arms=labels,**{k:z[k]for k in SIDES},
                     **{k:np.stack([item[k]for item in suite.values()])for k in FIELDS})
            if dest.exists():
                with np.load(dest,allow_pickle=False)as prev:
                    for k,v in pack.items():np.testing.assert_array_equal(v,prev[k])
            else:save_npz(dest,**pack)
            publish(flag,dict(spec=spec,arms=labels,digest=sha(dest),utc=utc()))
        if arms is None:arms=labels
        assert labels==arms
        tasks[t]=sha(flag)
    publish(note,dict(spec=spec,tasks=tasks,arms=arms,seconds=monotonic()-tick,utc=utc()))


@lru_cache(48)
def result(name,t,stage):
    note=mark(name,stage)
    ref=read(note)
    assert ref['spec']['inputs']==sha(marker(stage))
    dest=note.parent/(t+'.npz')
    flag=dest.with_suffix('.json')
    assert ref['tasks'][t]==sha(flag) and read(flag)['digest']==sha(dest)
    with np.load(dest,allow_pickle=False)as src:
        d=dict(src)
    assert d['arms'].tolist()==ref['arms']
    for k in SIDES:np.testing.assert_array_equal(d[k],batch(t,stage)[k])
    return d


def pick(d,arm):
    i=d['arms'].tolist().index(arm)
    return {k:d[k][i]for k in FIELDS}


def review_calibration(name):
    stage='cal'
    start=monotonic()
    input_=mark(name,stage)
    dest=input_.parent/'descriptive.json'
    if dest.exists():
        assert read(dest)['inputs']==sha(input_)
        return
    rows=[];by_seed=[];summary=defaultdict(list);counts=defaultdict(list)
    for t in TASKS:
        z=batch(t,stage)
        y=training(t)[z['ix']]
        d=result(name,t,stage)
        for arm in d['arms']:
            item=pick(d,arm)
            p=item['p'];a=item['pred'];r=item['request'];obs=item['observed']
            u=item['step']!=0
            mask=np.ones(len(y),bool)
            m=metrics(z,y,a,p)
            e=effects(z,y,a,p,mask)
            row=dict(task=t,arm=arm,**m,**e,search=(r>=0).sum()/len(SEEDS),
                without_hits=((r>=0)&~obs).sum()/len(SEEDS),retained=(obs&~u).sum()/len(SEEDS),
                selected=u.sum()/len(SEEDS))
            rows.append(row)
            for seed,v in zip(SEEDS,stats(y,a,p)):
                by_seed.append(dict(task=t,arm=arm,seed=seed,f1=v[0],auroc=v[4]))
            summary[arm].append([m[k]for k in ('macro_f1','auroc','brier')])
            counts[arm].append([row[k]for k in ('search','retained','improved','harmed')])
    for arm,x in summary.items():
        print(arm,*(round(v*100,4)for v in np.mean(x,0)),*(round(v,1)for v in np.sum(counts[arm],0)))
    reports={k:table(dest.parent/(k+'.csv'),v)for k,v in [('summary',rows),('seed',by_seed)]}
    publish(dest,dict(inputs=sha(input_),files=reports,seconds=monotonic()-start,utc=utc()))
