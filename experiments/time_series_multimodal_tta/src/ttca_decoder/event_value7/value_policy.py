"""Run the two decisions on chronological experience. No decision can see its own reward."""
from value_data import (np,SEED,SEEDS,TASKS,DAY,OUT,read,sha,Path,digest,publish,training,SETUP,save_npz,
                        positions,data,limits,utc,lru_cache,monotonic,ArgumentParser,Counter,table)
from value_panel import batch,marker,modify,posterior,PROMPTS,TEXT,TITLE,TOPICS
from value_check import metrics,brier,effects
from value_moments import (PLAN,cohort,train_policy,decisions,policy,SOURCE)
import value_moments
from collections import defaultdict

AUTO=(0,1)
FREE=(2,3)
ALL=(*AUTO,*FREE)
STATS=('p','pred','asked','request','observed','step')


def repeat(when,stage,mode,shuffle):
    for seed in SEEDS:
        yield train_policy(stage,when,mode,seed,shuffle)


def combine(models,stages,mode):
    result=defaultdict(list)
    for fit in models:
        for t,z in stages.items():
            result[t].append(decisions(z,fit,mode))
    return {t:tuple(np.stack(v)for v in zip(*rows)) for t,rows in result.items()}


def restrict(v,allowed):
    return np.where(allowed[:,:,None],v,-np.inf)


def forecast(z,learned,title,shuffled):
    value,steps=learned
    asked=value[:,:,FREE].max(-1)>0
    nil=policy(z,np.full_like(value,-np.inf),steps,FREE)
    controls=dict(fixed=nil,argmax={**nil,'pred':z['p'].argmax(-1)})
    for name,ids in [('history',(0,)),('target',(1,)),('initial',(2,)),('different',(3,)),
                     ('auto',AUTO),('writer',FREE),('all',ALL)]:
        if len(ids)==1:controls[name+'_direct']=policy(z,value,steps,ids,allow_stop=False,admit=False)
        controls[name+'_read']=policy(z,value,steps,ids,allow_stop=False)
        controls[name]=policy(z,value,steps,ids)
        if ids!=ALL:
            controls[name+'_matched']=policy(z,restrict(value+1.0,asked),steps,ids)
    controls['forced_read']=policy(z,value,steps,FREE,admit=False)
    controls['forced_both']=policy(z,value,steps,FREE,allow_stop=False,admit=False)
    controls['hidden']=policy(z,value,title[1],FREE,mode=TITLE)
    controls['shuffled_pre']=policy(z,shuffled[0],steps,FREE)
    controls['shuffled_all']=policy(z,*shuffled,FREE)
    return controls


def settings(stage):
    return dict(inputs=[sha(marker('fit')),sha(marker(stage)),sha(marker('cal'))],
            policy=sha(Path(__file__)),fit=sha(Path(value_moments.__file__)),config=PLAN,
            phase=stage,permitted_tasks=read(SETUP)['eligible'])


def save_policy(t,stage,z,candidates,actions,config,start):
    folder=SOURCE/stage
    path=folder/(t+'.npz')
    names=list(actions)
    record=dict(arms=names,ids=z['ids'],ix=z['ix'],dates=z['dates'],times=z['times'],
          before=candidates[0],after=candidates[1],title_step=candidates[2],
          **{k:np.stack([result[k] for result in actions.values()])for k in STATS})
    if path.exists():
        with np.load(path,allow_pickle=False) as prev:
            for k,v in record.items():np.testing.assert_array_equal(prev[k],v)
        checksum=sha(path)
    else:checksum=save_npz(path,**record)
    note=path.with_suffix('.json')
    publish(note,dict(spec=config,task=t,hash=checksum,n=len(z['ids']),utc=utc(),seconds=monotonic()-start))
    return sha(note)


def train(stage):
    folder=SOURCE/stage
    signature=settings(stage)
    if (folder/'complete.json').exists():
        assert read(folder/'complete.json')['spec']==signature
        for t in TASKS:result(t,stage)
        return
    assert not (OUT/'frozen.json').exists()
    start=monotonic()
    windows=defaultdict(dict)
    for t in TASKS:
        z=batch(t,stage)
        windows[int(z['times'].min())][t]=z
    digests={};timing=[]
    for when,stages in sorted(windows.items()):
        finished=[k for k in stages if (folder/(k+'.json')).is_file()]
        for t in finished:
            note=folder/(t+'.json')
            assert read(note)['spec']==signature and read(note)['hash']==sha(note.with_suffix('.npz'))
            digests[t]=sha(note)
        todo={k:v for k,v in stages.items() if k not in finished}
        pool=cohort(stage,when,TEXT)
        assert np.max(pool.end)<when
        timing.append(dict(begin=when,tasks=list(stages),latest=int(np.max(pool.end)),
            training=len(pool.end),counts=dict(Counter(pool.subjects.tolist()))))
        if not todo:continue
        print(utc(),when,'training',len(pool.end),'predicting',list(todo))
        actual=combine(repeat(when,stage,TEXT,False),todo,TEXT)
        placebo=combine(repeat(when,stage,TEXT,True),todo,TEXT)
        masked=combine(repeat(when,stage,TITLE,False),todo,TITLE)
        for t,z in todo.items():
            decisions=forecast(z,actual[t],masked[t],placebo[t])
            digests[t]=save_policy(t,stage,z,(*actual[t],masked[t][1]),decisions,signature,start)
        cohort.cache_clear()
    publish(folder/'complete.json',dict(spec=signature,tasks=digests,schedule=timing,seconds=monotonic()-start,utc=utc()))


@lru_cache(None)
def result(t,stage):
    dst=SOURCE/stage
    summary=read(dst/'complete.json')
    note=dst/(t+'.json')
    path=note.with_suffix('.npz')
    assert summary['spec']==settings(stage)
    assert summary['tasks'][t]==sha(note) and read(note)['hash']==sha(path)
    with np.load(path,allow_pickle=False) as f:
        d=dict(f)
    z=batch(t,stage)
    assert np.array_equal(d['ids'],z['ids'])
    return d


def inspect():
    start=monotonic()
    folder=SOURCE/'cal'
    path=folder/'diagnostic.json'
    if path.exists():return
    metrics_=[];audit=[];summary=defaultdict(list)
    for t in TASKS:
        z=batch(t,'cal')
        y=training(t)[z['ix']]
        d=result(t,'cal')
        for j,name in enumerate(d['arms']):
            p,pred=d['p'][j],d['pred'][j]
            score=metrics(z,y,pred,p)
            summary[name].append([score['macro_f1'],score['auroc'],score['brier']])
            counts=effects(z,y,pred,p,np.ones(len(y),bool))
            metrics_.append(dict(task=t,arm=name,**score))
            calls=(d['request'][j]>=0)
            used=(d['step'][j]>0)
            audit.append(dict(task=t,arm=name,search=float(calls.sum()/len(SEEDS)),
                retained_after_open=float(np.sum(d['observed'][j]&~used)/len(SEEDS)),**counts))
    for k,lst in summary.items():
        agg=np.mean(lst,axis=0)
        print(k,' '.join('%.4f'%v for v in agg))
    files={key:table(folder/(key+'.csv'),rows)for key,rows in [('metrics',metrics_),('actions',audit)]}
    publish(path,dict(files=files,source=sha(folder/'complete.json'),seconds=monotonic()-start,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=['cal','review'])
    opt=p.parse_args()
    train(opt.stage)
    if opt.stage=='cal':inspect()
