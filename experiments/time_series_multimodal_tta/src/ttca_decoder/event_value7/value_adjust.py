"""Apply residual evidence without access to unselected articles, including a fully competing title reader."""
from value_data import (np,SEEDS,SEED,TASKS,OUT,Path,monotonic,utc,sha,table,publish,read,
                        training,ArgumentParser,defaultdict)
from value_trials import freeze,absent,review_calibration
from value_check import metrics
from value_panel import batch,posterior,PROMPTS
from value_contrast import condition
from value_partial import PLAN,DIR,result
from value_actions import execute,choose,WRITER,PASSIVE
import value_actions as cr
import value_agent as writer

REPORT=DIR/'screen'
SCALE=(1.,2.,4.)


def modify(z,index,direction,scale,retain=None,delay=0):
    """Opening, failure and retention are distinct. Prior articles come only from this strategy's own history."""
    b=np.arange(len(z['times']))
    j=index.clip(min=0)
    active=index>=0
    valid=active&(z['wording'][b,j]!='')
    opened=valid&(z['doc'][b,j]!='')
    d=direction[b,j]
    d=np.where(opened[...,None],d,0.)
    if delay:
        prior=np.searchsorted(z['times'],z['times'])-delay
        d=np.where((prior>=0)[None,:,None],d[:,prior.clip(min=0)],0.)
    factor=np.where(opened&np.any(d!=0,axis=-1),scale,0.)
    if retain is not None:factor[retain]=0.
    q=condition(z['p'],d,factor)
    return dict(asked=active,request=np.where(valid,index,-1),observed=opened,
                step=factor,p=q,pred=posterior(z,q))


def diagnostic():
    dest=REPORT/'complete.json'
    if dest.exists():return
    assert not (OUT/'frozen.json').exists()
    start=monotonic();items=[];summary=defaultdict(list)
    for t in TASKS:
        z=batch(t,'cal')
        y=training(t)[z['ix']]
        slopes=result('cal',t)
        for kind in PLAN:
            for j,arm in enumerate(PROMPTS):
                for k in SCALE:
                    a=modify(z,np.full_like(z['pred'],j),slopes[kind],k)
                    m=metrics(z,y,a['pred'],a['p'])
                    items.append(dict(task=t,query=arm,head=kind,scale=k,**m))
                    summary[kind,arm,k].append([m['macro_f1'],m['auroc'],m['brier']])
    rows=[]
    for (h,q,k),v in summary.items():
        mean=np.mean(v,0)
        rows.append(dict(head=h,query=q,scale=k,macro_f1=mean[0],auroc=mean[1],brier=mean[2]))
    for h in PLAN:
        view=[r for r in rows if r['head']==h]
        print(h,' '.join(q+' '+','.join('%.3f'%(r['macro_f1']*100)for r in view
                         if r['query']==q)for q in PROMPTS))
    files={k:table(REPORT/(k+'.csv'),v)for k,v in [('summary',rows),('details',items)]}
    publish(dest,dict(source=sha(Path(__file__)),predictions=sha(DIR/'cal/complete.json'),
                  tables=files,seconds=monotonic()-start,utc=utc()))


def matched(stage,head,scale):
    label='partial_'+head+'_'+str(scale).replace('.','p')
    def collection(t,s):
        z=batch(t,s)
        slopes=result(s,t)
        val=cr.result(t,s)
        agent=writer.ask(z,s)
        forced=writer.ask(z,s,key='forced')
        post=val['post']
        src=slopes[head]
        run=lambda idx:modify(z,idx,src,scale)
        def gated(idx):
            gate=execute(z,idx,post)
            return modify(z,idx,src,scale,retain=gate['step']==0.)
        active=agent>=0
        automatic=choose(val['pre'],PASSIVE,schedule=active)
        free=choose(val['pre'],WRITER)
        out=dict(fixed=absent(z),full=run(agent),keep=gated(agent),forced=run(forced),
                forced_keep=gated(forced),shuffle=run(writer.ask(z,s,'shuffle')),
                shuffle_matched=run(np.where(active,writer.ask(z,s,'shuffle','forced'),-1)),
                topic=run(writer.ask(z,s,'topic')),auto=run(automatic),auto_keep=gated(automatic),
                auto_priced=run(choose(val['pre'],PASSIVE)),free=run(free),free_keep=gated(free),
                title=modify(z,agent,slopes['title'],scale),
                past=modify(z,agent,src,scale,delay=1))
        for j,q in enumerate(PROMPTS):
            request=np.full_like(agent,j)
            out[q]=run(request)
            out[q+'_matched']=run(np.where(active,j,-1))
            out[q+'_keep']=gated(np.where(active,j,-1))
            out[q+'_title']=modify(z,request,slopes['title'],scale)
        return out
    source=dict(head=head,scale=scale,predictions=sha(DIR/stage/'complete.json'),
           software=sha(Path(__file__)),decisions=writer.contract(stage))
    freeze(label,stage,source,collection)
    if stage=='cal':review_calibration(label)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=['cal','review'])
    p.add_argument('--head',choices=PLAN)
    p.add_argument('--scale',type=float,choices=SCALE)
    opt=p.parse_args()
    if opt.head is None:
        assert opt.stage=='cal'
        diagnostic()
    else:
        assert opt.scale in SCALE
        matched(opt.stage,opt.head,opt.scale)
