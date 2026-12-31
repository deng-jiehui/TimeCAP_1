"""Anchor ambiguous preferences near the frozen policy. Keep the same pairs, optimizer and order."""
from value_data import (Path,OUT,np,SEEDS,sha,read,publish,table,utc,monotonic,digest,
                        ArgumentParser,lru_cache,TASKS)
from value_lessons import (schedule,schedule_path,MODES,ADAPT,curriculum,contrasts,permutation)
from value_agent import ask,intervention,decisions
from value_panel import batch
from value_trials import freeze,review_calibration,mark
from unittest.mock import patch
from contextlib import contextmanager
import value_actions as credit
import value_policy as direct

HERE=OUT/'bounded_utility'
RULE='same sampled comparisons; soft preference with confidence total/(total+running mean of mature totals)'


def file(stage,mode,seed):return HERE/stage/'actions'/(mode+'_'+str(seed)+'.json')


def preparation(stage):return HERE/stage/'price.json'


def moments(rows,mode,seed):
    order=permutation(rows,np.random.default_rng(seed)) if mode=='shuffle'else np.arange(len(rows))
    weight=[sum(p['weight']for p in contrasts(row,rows[i]['gains'],mode)) for row,i in zip(rows,order)]
    a=np.asarray(weight)
    return a[a>0]


def effective(x):
    return float(x.sum()**2/max(float(x@x),1.e-30))


def rules(stage):
    return dict(parent=sha(schedule_path(stage)),source=sha(Path(__file__)),objective=RULE,version=1)


def prepare(stage):
    tic=monotonic()
    flag=preparation(stage)
    spec=rules(stage)
    if flag.exists():
        assert spec==read(flag)['spec']
        return
    assert not (OUT/'frozen.json').exists()
    summary=[];prices={}
    for mode in MODES:
        for seed in SEEDS:
            total,mass=0.,0
            for block in schedule(stage)['updates']:
                rows=block['rows']
                assert max(r['end']for r in rows)<block['cut']
                values=moments(rows,mode,seed)
                assert len(values)==block['info'][mode+'_'+str(seed)]['informative']
                total+=float(values.sum());mass+=len(values)
                prior=total/max(mass,1)
                assert prior>0.
                level=float(values.mean()) if len(values) else 0.
                confidence=values/(values+prior)
                assert np.all((confidence>0)&(confidence<1))
                key=digest([mode,seed,[r['id']for r in rows]])
                prices[key]=dict(running=prior,local=level)
                if len(values):
                    summary.append(dict(mode=mode,seed=seed,cut=block['cut'],informative=len(values),
                        raw_effective=effective(values),soft_effective=effective(confidence),
                        max_weight=float(values.max()/level),scale=prior,mean_conf=float(confidence.mean()),
                        max_conf=float(confidence.max()),top_decile=float(np.sort(values)[-max(1,len(values)//10):].sum()/values.sum())))
                    if mode=='joint' and seed==SEEDS[0]:
                        print(utc(),mode,seed,len(values),'effective',
                              round(effective(values),2),round(effective(confidence),2),'mean',round(confidence.mean(),4))
    saved=table(flag.with_suffix('.csv'),summary)
    publish(flag,dict(spec=spec,table=saved,prices=prices,utc=utc(),seconds=monotonic()-tic))


def context(stage):
    book=read(preparation(stage))
    assert book['spec']==rules(stage)
    def sample(rows,mode,seed):
        original,stats=curriculum(rows,mode,seed)
        key=digest([mode,seed,[r['id']for r in rows]])
        scale=book['prices'][key]
        denom=scale['running']
        def strength(w):
            a=w*scale['local']
            return a/(a+denom)
        transformed=[[(h,j,strength(w))for h,j,w in group]for group in original]
        for a,b in zip(original,transformed,strict=True):
            assert all(u[:2]==v[:2] and 0<v[2]<1 for u,v in zip(a,b,strict=True))
        return transformed,stats
    return sample


def objective(score,ref,certainty):
    import torch
    from value_adapter import OPT
    delta=(score-ref).reshape(-1,2)
    advantage=OPT['beta']*(delta[:,0]-delta[:,1])
    target=.5+.5*certainty
    return torch.nn.functional.binary_cross_entropy_with_logits(advantage,target)


@contextmanager
def apply(stage):
    import value_adapter as net
    params=net.settings
    def settings(stage):
        return dict(params(stage),bounded=sha(preparation(stage)),criterion=RULE,network=sha(Path(net.__file__)))
    def same_reference(part):return ADAPT/'reference'/(part+'.json')
    # The original training plan stays immutable. Only the pair confidence and output directory change.
    with patch.multiple(net,ADAPT=HERE,refpath=same_reference,settings=settings,loss=objective,
                        curriculum=context(stage)):
        yield net


def choices(z,stage,mode,field='choice'):
    result=[]
    for seed in SEEDS:
        obj=read(file(stage,mode,seed))
        assert obj['spec']['config']['bounded']==sha(preparation(stage))
        assert digest(obj['rows'])==obj['digest']
        assert obj['spec']['seed']==seed and obj['spec']['mode']==mode
        by_id={r['id']:r for r in obj['rows']}
        result.append([by_id[uid][field]for uid in z['ids']])
    return np.array(result)


def predictions(t,stage):
    z=batch(t,stage)
    output=credit.result(t,stage)
    request=choices(z,stage,'joint')
    force=choices(z,stage,'joint','forced')
    arms=intervention(z,request,force,choices(z,stage,'shuffle'),choices(z,stage,'topic'),
            output['post'],output['pre'],direct.result(t,stage),choices(z,stage,'shuffle','forced'))
    original=ask(z,stage)
    raw=ask(z,stage,key='forced')
    arms['original_joint']=credit.execute(z,original,output['post'])
    arms['original_topic_same_skip']=credit.execute(z,np.where(request>=0,raw,-1),output['post'])
    arms['original_skip_new_topic']=credit.execute(z,np.where(original>=0,force,-1),output['post'])
    return arms


def compare(stage):
    cfg=dict(price=sha(preparation(stage)),weights=[[sha(file(stage,m,s))for s in SEEDS]for m in MODES],
                 control=sha(mark('joint',stage)),script=sha(Path(__file__)))
    freeze('soft',stage,cfg,predictions)
    if stage=='cal':review_calibration('soft')


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=['cal','review'])
    cli.add_argument('job',choices=['prepare','train','predict'])
    cli.add_argument('--physical',type=int,choices=(0,1))
    cli.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    opt=cli.parse_args()
    if opt.job=='prepare':prepare(opt.stage)
    if opt.job=='predict':compare(opt.stage)
    if opt.job=='train':
        assert opt.physical in (0,1)
        with apply(opt.stage)as learner:learner.run(opt.stage,opt.modes,SEEDS,opt.physical)
