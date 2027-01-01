"""Does the decision state suppress a useful ranking? Replay previously issued probabilities; no refitting."""
from value_data import (OUT,Path,TASKS,SEED,SEEDS,read,sha,digest,utc,monotonic,publish,table,Counter,np,
                         ArgumentParser,lru_cache,defaultdict,stats,training,vote)
from value_trials import mark,result,pick
from value_last import source_free
from value_widen import store
from batch_decision import Engine,kernel
from value_check import metrics
import batch_decision,value_last,value_trials

ADDRESS=OUT/'diagnosis'/'sequential'
LABELS={'semantic':('routine','automated','statistical'),
        'isolate':('agent','reference','lag1','numbers','width'),
        'chrono':('full_prior_vector','full_prior_language','surplus_language','center_broad'),
        'follow':('language_lessons','language_open','semantic_exact','confirm','complete'),
        'recipe':('original','evolved','auto','formula','auto_always','formula_always','evolved_always'),
        'relearn':('experience','experience_matched','shuffled')}
CASES=('archived','base','actions','joint','autonomous','maximum')
HISTORY=63


def issue(mx,warm,post,fallback=None,hold=None):
    # Preserve an unchanged decision exactly, even when the preceding actions of the two arms differed.
    count=len(post)
    h,m=HISTORY,post.shape[1]
    init=warm[-h:].argmax(-1)
    actions=np.r_[np.full(h-len(init),-1),init,np.zeros(count,dtype=int)]
    f,b=mx
    who=np.arange(m)
    for i in range(count):
        if hold is not None and hold[i]:
            actions[h+i]=fallback[i]
            continue
        mask=actions[None,i:i+h]==who[:,None]
        n=mask.sum(1)
        offset=(mask*b[i,who,n]).sum(-1)
        slope=f[i,who,n]+(mask*b[i,who,n+1]).sum(-1)-offset
        actions[h+i]=(offset+slope*post[i]).argmax()
    return actions[h:]


def conditional(mx,warm,prior,action,p):
    # Keep the pre-event soft state and past classes of the no-search control.
    count=len(p);h=HISTORY
    labels=warm[-h:].argmax(-1)
    seq=np.r_[np.full(h-len(labels),-1),labels,action]
    views=np.lib.stride_tricks.sliding_window_view(seq,h)[:count]
    score=np.empty_like(prior)
    row=np.arange(count)
    for c in range(prior.shape[-1]):
        mask=views==c;n=mask.sum(1)
        f,b=mx
        off=(mask*b[row,c,n]).sum(-1)
        delta=f[row,c,n]+(mask*b[row,c,n+1]).sum(-1)-off
        score[:,c]=off+delta*p[:,c]
    return score.argmax(-1)


def replay(warm,fixed,probabilities):
    mx=kernel(warm,fixed,HISTORY+1)
    baseline=issue(mx,warm,fixed)
    np.testing.assert_array_equal(conditional(mx,warm,fixed,baseline,fixed),baseline)
    records={}
    memo={}
    for key,p in probabilities.items():
        identity=p.tobytes()
        if identity not in memo:
            same=(fixed==p).all(1)
            if same.all():
                memo[identity]=dict(base=baseline,actions=baseline,joint=baseline,
                                    autonomous=baseline,maximum=fixed.argmax(-1))
            else:
                alt=kernel(warm,p,HISTORY+1)
                charge=conditional(mx,warm,fixed,baseline,p)
                keep=issue(mx,warm,p,baseline,same)
                joint=issue(alt,warm,p,baseline,same)
                whole=issue(alt,warm,p)
                for a in (charge,keep,joint):np.testing.assert_array_equal(a[same],baseline[same])
                memo[identity]=dict(base=charge,actions=keep,joint=joint,autonomous=whole,maximum=p.argmax(-1))
        records[key]=memo[identity]
    return records


def config(s):
    return dict(s=s,parents={k:sha(mark(k,s))for k in LABELS},rules=list(CASES),labels=digest(LABELS),
           history=HISTORY,seed=SEED,seeds=list(SEEDS),code=sha(Path(__file__)),
           functions=[sha(Path(m.__file__))for m in (batch_decision,value_last,value_trials)])


def endpoint(t,s):return ADDRESS/s/(t+'.json')


def prepare(t,s):
    a,prior=('fit','cal')if s=='cal'else ('cal','review')
    assert prior==s
    z=source_free(t,s)
    old=source_free(t,a)
    mask=old['times']<min(z['times'])
    warm=old['p'][:,mask].mean(0)[-HISTORY:]
    assert len(warm)>0
    frames={}
    for trial,arms in LABELS.items():
        pack=result(trial,t,s)
        np.testing.assert_array_equal(pack['ids'],z['ids'])
        for arm in arms:frames[trial+'.'+arm]=pick(pack,arm)
    np.testing.assert_array_equal(frames['semantic.routine']['p'],z['p'])
    valid=[key for key in frames]
    forecasts=[]
    for i in range(len(SEEDS)):
        collection=replay(warm,z['p'][i],{k:a['p'][i]for k,a in frames.items()})
        preds=[]
        for k in valid:
            choices=collection[k]
            assert list(choices)==list(CASES[1:])
            preds.append(np.stack([frames[k]['pred'][i],*choices.values()]))
        forecasts.append(np.stack(preds))
    y=np.stack(forecasts,axis=2)
    return dict(ids=z['ids'],ix=z['ix'],cases=list(CASES),names=valid,pred=y,
           p=np.stack([frames[k]['p']for k in valid]))


def compile_task(t,s):
    p=endpoint(t,s);f=p.with_suffix('.npz');spec=config(s)
    if not p.is_file():
        tic=monotonic()
        assert not (OUT/'frozen.json').exists()
        info=prepare(t,s)
        publish(p,dict(config=spec,output=store(f,info),utc=utc(),seconds=monotonic()-tic))
    m=read(p)
    assert m['config']==spec and m['output']==sha(f)
    print(utc(),t,round(m['seconds'],1))


def load(t,s):
    p=endpoint(t,s);f=p.with_suffix('.npz')
    m=read(p)
    assert m['config']==config(s) and m['output']==sha(f)
    with np.load(f,allow_pickle=False)as fh:return dict(fh)


def assess():
    s='cal'
    dest=ADDRESS/s/'diagnostic.json'
    tic=monotonic()
    if dest.exists():
        assert read(dest)['config']==config(s)
        return
    rows=[];summary=defaultdict(list)
    for t in TASKS:
        z=load(t,s)
        y=training(t)[z['ix']]
        for j,name in enumerate(z['names']):
            p=z['p'][j]
            for k,mode in enumerate(z['cases']):
                a=z['pred'][j,k]
                m=metrics(z,y,a,p)
                rows.append(dict(task=t,name=name,action=mode,**m))
                summary[name,mode].append(m['macro_f1'])
    for name in z['names']:
        print(name,*(round(np.mean(summary[name,m])*100,3)for m in CASES))
    publish(dest,dict(config=config(s),table=table(dest.with_suffix('.csv'),rows),seconds=monotonic()-tic,
                     utc=utc()))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    s=p.parse_args().stage
    for t in TASKS:compile_task(t,s)
    if s=='cal':assess()
