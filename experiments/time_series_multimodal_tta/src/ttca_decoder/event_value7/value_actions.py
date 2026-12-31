"""One public query per active decision. Separate issue-time actions from after-reading choices."""
from value_increment import (np,FIELDS,OPTIONS,WEIGHT,estimates,TAU,learn,population,pre_inputs,post_inputs,
             TASKS,SEEDS,DAY,OUT,utc,read,sha,publish,Path,marker,batch,monotonic,ArgumentParser)
from value_data import save_npz,lru_cache,training,table,stats,digest
from value_memory import lookup
from value_contrast import condition
from value_panel import posterior,PROMPTS,TEXT,TITLE
from value_check import metrics,effects,brier
from collections import defaultdict
import value_increment as train
import value_memory
import value_trees

DIR=train.FOLDER/'regression'
RAW=('p','pred','asked','request','observed','step','mix')
WRITER=(2,3)
PASSIVE=(0,1)
BOTH=PASSIVE+WRITER
A=FIELDS.index('absolute')
F=FIELDS.index('fresh')
I=FIELDS.index('current')


def choose(pre,actions,rank=F,pricing=A,forced=False,schedule=None):
    """No current article, article availability, or post-search features are arguments of this function."""
    available=np.asarray(actions)
    rank_value=pre[:,:,available,rank]
    action=available[rank_value.argmax(-1)]
    if schedule is None:
        offer=np.take_along_axis(pre[:,:,:,pricing],action[:,:,None],axis=-1)[:,:,0]
        schedule=np.ones_like(action,dtype=bool) if forced else offer>0.
    return np.where(schedule,action,-1)


def execute(z,request,post,guard=True,adaptive=False,past=False,substitute=False,mode=TEXT,
            fraction=WEIGHT,tau=TAU,exponent=1.,align=None):
    """Only the selected response is used, including in future history."""
    j=request.clip(min=0)
    rows=np.arange(request.shape[1])
    asked=request>=0
    issue=request.copy()
    issue[asked & (z['wording'][rows,j]=='')]=-1
    opened,mu,x,old=lookup(z,issue,mode=mode)
    # Masked means the identical article without text. In a contrast the two readings then coincide.
    available=opened & np.any(x!=0,axis=-1)
    evidence=np.take_along_axis(post,j[:,:,None,None],axis=2)[:,:,0,:]
    use=available.copy()
    if guard:use &= evidence[:,:,A]>0
    mix=np.full(asked.shape,fraction,float)
    if adaptive:
        # Maximize predicted benefit of current evidence among the two predeclared step sizes.
        better=evidence[:,:,I]>evidence[:,:,A]
        mix[better]=1.
        use=available & (np.maximum(evidence[:,:,I],evidence[:,:,A])>0)
    if align is not None:
        use=align['step']>0
        mix=align['mix'].copy()
    if past:mix[:]=0
    if substitute:x=old
    step=np.where(use,tau,0.)
    change=mu+mix[:,:,None]*(x-mu)
    if exponent!=1.:
        change=change+(exponent-1)/tau*np.log(np.maximum(z['p'],1.e-12))
    q=condition(z['p'],change,step)
    predicted=posterior(z,q)
    keep=~use
    assert np.array_equal(q[keep],z['p'][keep]) and np.array_equal(z['pred'][keep],predicted[keep])
    assert np.all(~use|opened)
    return dict(p=q,pred=predicted,asked=asked,request=issue,observed=opened,step=step,mix=mix)


def groups(z,pre,post,noise,proposal=None):
    base_request=choose(pre,WRITER) if proposal is None else proposal
    auto_request=choose(pre,PASSIVE)
    active=base_request>=0
    same_request=choose(pre,PASSIVE,schedule=active)
    out={}
    out['agent']=execute(z,base_request,post)
    out['auto']=execute(z,auto_request,post)
    out['same_budget_auto']=execute(z,same_request,post)
    out['same_budget_first']=execute(z,np.where(active,2,-1),post)
    out['same_budget_second']=execute(z,np.where(active,3,-1),post)
    out['always_search']=execute(z,choose(pre,WRITER,forced=True),post)
    out['force_update']=execute(z,base_request,post,guard=False)
    out['disable_both']=execute(z,choose(pre,WRITER,forced=True),post,guard=False)
    out['historical_offset']=execute(z,base_request,post,past=True,align=out['agent'])
    out['previous_issue']=execute(z,base_request,post,substitute=True,align=out['agent'])
    out['omit_body']=execute(z,base_request,post,mode=TITLE)
    out['no_search']=execute(z,np.full_like(base_request,-1),post)
    out['permute']=execute(z,choose(noise[0],WRITER),noise[1])
    out['permute_topic']=execute(z,choose(noise[0],WRITER,schedule=active),post)
    out['adjusted']=execute(z,base_request,post,adaptive=True)
    out['auto_adjusted']=execute(z,auto_request,post,adaptive=True)
    for label,index in [('free',WRITER),('automatic',PASSIVE)]:
        out[label+'_decision']=execute(z,choose(pre,index,rank=6,pricing=I),post)
        out[label+'_absolute']=execute(z,choose(pre,index,rank=A),post)
        out[label+'_only_fresh']=execute(z,choose(pre,index,pricing=F),post)
        out[label+'_current']=execute(z,choose(pre,index,rank=I,pricing=I),post,fraction=1.)
    for tag,rec in out.items():
        if tag.startswith('same_budget_'):
            assert np.array_equal(rec['asked'],out['agent']['asked'])
    return out


def config(stage):
    return dict(source=sha(Path(__file__)),feedback=sha(Path(train.__file__)),
                trees=sha(Path(value_trees.__file__)),reference=sha(Path(value_memory.__file__)),smoothing=WEIGHT,scale=TAU,
                seeds=list(SEEDS),stage=stage,labels_through='fit' if stage=='cal'else 'cal',
                inputs={k:sha(marker(k))for k in dict.fromkeys(('fit','cal',stage))})


def store(t,stage,source,estimates_,control,when):
    z=batch(t,stage)
    arms=groups(z,*estimates_,control)
    path=DIR/stage/(t+'.npz')
    arr=dict(arms=list(arms),ids=z['ids'],ix=z['ix'],dates=z['dates'],times=z['times'],
             pre=estimates_[0],post=estimates_[1],permuted_pre=control[0],permuted_post=control[1],
             **{k:np.stack([s[k]for s in arms.values()])for k in RAW})
    if path.exists():
        with np.load(path,allow_pickle=False) as prev:
            for k,v in arr.items():np.testing.assert_array_equal(prev[k],v)
        stamp=sha(path)
    else:stamp=save_npz(path,**arr)
    return publish(path.with_suffix('.json'),dict(task=t,spec=source,digest=stamp,when=when,utc=utc()))


def scores(models,records):
    estimate=defaultdict(list)
    for model in models:
        for t,z in records.items():
            estimate[t].append(estimates(z,model))
    return {t:tuple(np.stack(x) for x in zip(*blocks)) for t,blocks in estimate.items()}


def run(stage):
    start=monotonic()
    source=config(stage)
    folder=DIR/stage
    if (folder/'complete.json').exists():
        assert read(folder/'complete.json')['spec']==source
        for t in TASKS:result(t,stage)
        return
    assert not (OUT/'frozen.json').exists()
    schedule=defaultdict(dict)
    for t in TASKS:
        z=batch(t,stage)
        schedule[int(z['times'][0])][t]=z
    digests={};summary=[]
    for when,stories in sorted(schedule.items()):
        for t in list(stories):
            p=folder/(t+'.json')
            if p.exists():
                assert read(p)['spec']==source and read(p)['digest']==sha(p.with_suffix('.npz'))
                digests[t]=sha(p)
                del stories[t]
        data=population(stage,when)
        summary.append(dict(cut=when,last=int(data['end'].max()),n=len(data['ids']),ids=digest(data['ids'].tolist())))
        print(utc(),'feedback',len(data['ids']),when,'decisions',list(stories))
        if not stories:continue
        def train_once():
            for seed in SEEDS:
                model=learn(stage,when,seed)
                sample=post_inputs(next(iter(stories.values())))
                value_trees.persist(folder,when,seed,model[1],sample.reshape(-1,sample.shape[-1]),source)
                yield model
        actual=scores(train_once(),stories)
        control=scores((learn(stage,when,s,True)for s in SEEDS),stories)
        for t in stories:
            digests[t]=store(t,stage,source,actual[t],control[t],when)
        population.cache_clear()
    publish(folder/'complete.json',dict(spec=source,tasks=digests,schedule=summary,
            utc=utc(),seconds=monotonic()-start))


@lru_cache(None)
def result(t,stage):
    path=DIR/stage/(t+'.npz')
    top=read(path.parent/'complete.json')
    assert top['spec']==config(stage) and top['tasks'][t]==sha(path.with_suffix('.json'))
    assert read(path.with_suffix('.json'))['digest']==sha(path)
    with np.load(path,allow_pickle=False) as f:d=dict(f)
    assert np.array_equal(d['ids'],batch(t,stage)['ids'])
    return d


def inspect():
    start=monotonic()
    folder=DIR/'cal'
    report=folder/'diagnostic.json'
    if report.exists():return
    logs=defaultdict(list);outputs=defaultdict(list)
    for t in TASKS:
        d=result(t,'cal')
        z=batch(t,'cal')
        y=training(t)[d['ix']]
        for i,name in enumerate(d['arms']):
            p=d['p'][i];a=d['pred'][i]
            perf=metrics(z,y,a,p)
            logs['scores'].append(dict(task=t,arm=name,**perf))
            audit=effects(z,y,a,p,np.ones(len(y),bool))
            asked=d['asked'][i]
            opened=d['observed'][i]
            applied=d['step'][i]>0
            logs['counts'].append(dict(task=t,arm=name,requested=asked.sum()/len(SEEDS),
                returned=opened.sum()/len(SEEDS),retained=(opened&~applied).sum()/len(SEEDS),**audit))
            outputs[name].append([perf['macro_f1'],perf['auroc'],perf['brier']])
    for name,rows in outputs.items():print(name,*(round(x*100,4)for x in np.mean(rows,0)))
    fields={k:table(folder/(k+'.csv'),v)for k,v in logs.items()}
    publish(report,dict(tables=fields,utc=utc(),inputs=sha(folder/'complete.json'),seconds=monotonic()-start))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    stage=p.parse_args().stage
    run(stage)
    if stage=='cal':inspect()
