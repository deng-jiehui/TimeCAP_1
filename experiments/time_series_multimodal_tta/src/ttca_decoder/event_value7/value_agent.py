"""Paired interventions on the learned writer, skip choice, obtained answer and retention policy."""
from value_data import (Path,SEEDS,read,publish,sha,digest,utc,ArgumentParser,training,np,lru_cache)
from value_panel import batch,TITLE,TEXT,PROMPTS,posterior
from value_actions import execute,choose,A,F,I,WRITER,PASSIVE
from value_moments import policy
from value_lessons import ADAPT,MODES,schedule_path
from value_trials import freeze,review_calibration,absent
import value_policy as direct
import value_actions as credit


def decisions(stage,mode,seed):
    return ADAPT/stage/'actions'/(mode+'_'+str(seed)+'.json')


@lru_cache(None)
def actions(stage,mode,seed):
    item=read(decisions(stage,mode,seed))
    assert item['spec']['config']['policy']==sha(schedule_path(stage))
    assert item['spec']['seed']==seed and item['spec']['mode']==mode
    assert digest(item['rows'])==item['digest']
    update=read(schedule_path(stage))['updates']
    plan={r['id']:r for r in item['rows']}
    assert len(plan)==len(item['rows'])
    for r in plan.values():
        k=r['update']
        h=update[k]
        assert h['latest']<h['cut']<=r['cut'] and r['task'] in h['tasks']
        assert r['choice'] in (-1,r['forced']) and r['forced'] in WRITER
    return plan


def ask(z,stage,mode='joint',key='choice'):
    return np.array([[actions(stage,mode,seed)[uid][key]for uid in z['ids']]for seed in SEEDS])


def by_action(z,idx,steps,mode=TEXT):
    code=np.arange(steps.shape[2])
    value=np.where(code==idx[:,:,None],1.,-1.)
    out=policy(z,value,steps,tuple(code),mode)
    np.testing.assert_array_equal(out['asked'],idx>=0)
    return out


def intervention(z,request,forced,shifted,topic,post,pre,moment,permuted):
    active=request>=0
    prior=lambda j:np.where(active,j,-1)
    run=lambda req,**opt:execute(z,req,post,**opt)
    agent=run(request)
    results=dict(fixed=absent(z),joint=agent,
        without_skip=run(forced),without_keep=run(request,guard=False),
        without_both=run(forced,guard=False),shuffle=run(shifted),topic=run(topic),
        topic_skip_fixed=run(prior(topic)),shuffle_skip_fixed=run(prior(permuted)),
        only_past=run(request,past=True,align=agent),
        stale=run(request,substitute=True,align=agent),
        mask=run(request,mode=TITLE),
        read_title=by_action(z,request,moment['title_step'],TITLE),
        raw_reader=by_action(z,request,moment['after']),
        adaptive=run(request,adaptive=True),
        fresh=run(request,guard=False,fraction=1.),
        free=run(choose(pre,WRITER)),
        auto=run(choose(pre,PASSIVE)),
        auto_force=run(choose(pre,PASSIVE,forced=True)),
        auto_matched=run(choose(pre,PASSIVE,schedule=active)))
    for j,name in enumerate(PROMPTS):
        results[name+'_matched']=run(prior(j))
        results[name+'_forced']=run(np.full_like(request,j))
        results[name+'_unguarded']=run(np.full_like(request,j),guard=False)
        results[name+'_fresh']=run(prior(j),guard=False,fraction=1.)
    for name in ('topic_skip_fixed','shuffle_skip_fixed','auto_matched',*(q+'_matched'for q in PROMPTS)):
        np.testing.assert_array_equal(results[name]['asked'],active)
    np.testing.assert_array_equal(results['mask']['p'],z['p'])
    return results


def collection(t,stage):
    z=batch(t,stage)
    replay=credit.result(t,stage)
    return intervention(z,ask(z,stage),ask(z,stage,key='forced'),ask(z,stage,'shuffle'),
                        ask(z,stage,'topic'),replay['post'],replay['pre'],direct.result(t,stage),
                        ask(z,stage,'shuffle','forced'))


def contract(stage):
    return dict(software=sha(Path(__file__)),policy=sha(credit.DIR/stage/'complete.json'),
                moments=sha(direct.SOURCE/stage/'complete.json'),
                actions=[[sha(decisions(stage,m,s))for s in SEEDS]for m in MODES])


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=['cal','review'])
    stage=p.parse_args().stage
    freeze('joint',stage,contract(stage),collection)
    if stage=='cal':review_calibration('joint')
