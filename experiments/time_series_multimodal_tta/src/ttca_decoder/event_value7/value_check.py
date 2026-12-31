"""Unchanged prior, pure decision control and untrained paired action diagnostics (fit and cal only)."""
from value_data import (OUT,TASKS,SEEDS,Path,read,sha,table,publish,stats,vote,training,limits,
        np,Counter,utc,ArgumentParser,monotonic,defaultdict)
from value_panel import (marker,batch,modify,PROMPTS,TEXT,TITLE,AUTO,TOPICS,TARGET)

DIR=OUT/'diagnosis/action'
STEP=.25
MEASURES=('macro_f1','kappa','ba','accuracy','auroc')


def brier(p,y):
    return .5*np.square(p-np.eye(p.shape[-1])[y]).sum(-1)


def metrics(z,y,pred,p):
    scores=stats(y,pred,p)
    return dict(**dict(zip(MEASURES,scores.mean(0))),brier=brier(p,y).mean(),
            sd_f1=scores[:,0].std(ddof=1))


def actions(z,y):
    p=z['p']
    yield 'fixed',p,z['pred'],np.zeros(len(y))
    yield 'argmax',p,p.argmax(-1),np.zeros(len(y))
    for k,label in enumerate(PROMPTS):
        for mode in (TEXT,TITLE):
            w=z[mode][:,k]
            updated,hard=modify(z,w,STEP)
            yield label+'_'+mode,updated,hard,1.-w[:,-1]


def effects(z,y,pred,p,mask):
    before=z['pred'][:,mask]
    a=pred[:,mask]
    prev=z['p'][:,mask]
    q=p[:,mask]
    b=vote(before,p.shape[-1])
    act=vote(a,p.shape[-1])
    correct=b==y[mask]
    ok=act==y[mask]
    diff=(brier(prev,y[mask])-brier(q,y[mask])).mean(0)
    return dict(n=int(mask.sum()),changed=int((b!=act).sum()),improved=int((~correct & ok).sum()),
                harmed=int((correct & ~ok).sum()),same_hard=int((before==a).all(0).sum()),
                changed_prob=int(np.any(q!=prev,axis=(0,2)).sum()),
                brier_gain=diff.mean(),better=int((diff>1.e-12).sum()),worse=int((diff< -1.e-12).sum()))


def run(stage):
    assert stage in ('fit','cal') and not (OUT/'frozen.json').exists()
    start=monotonic()
    folder=DIR/stage
    mark=folder/'complete.json'
    if mark.exists():
        assert read(mark)['inputs']==sha(marker(stage))
        return
    rows=[];scores=[];quality=[]
    aggregate=defaultdict(list)
    for t in TASKS:
        z=batch(t,stage)
        y=training(t)[z['ix']]
        for lab,p,pred,w in actions(z,y):
            metrics_=metrics(z,y,pred,p)
            aggregate[lab].append(np.array(list(metrics_.values())))
            scores.append(dict(task=t,action=lab,n=len(y),**metrics_))
            if lab in ('fixed','argmax'):continue
            k=PROMPTS.index(lab.split('_')[0])
            for role in ['all',*sorted(set(z['stream'][:,k]))]:
                mask=np.ones(len(y),bool) if role=='all' else z['stream'][:,k]==role
                row=dict(task=t,action=lab,source=role or 'empty',weight=w[mask].mean())
                rows.append(dict(row,**effects(z,y,pred,p,mask)))
            if lab.endswith('_body'):
                quality.append(dict(task=t,action=lab,n=len(y),valid=int((z['status'][:,k]=='search').sum()),
                        no_hits=int((z['status'][:,k]=='empty').sum()),invalid=int((z['status'][:,k]=='invalid').sum()),
                        stop=int((z['status'][:,k]=='stop').sum()),neutral=int((z[TEXT][:,k].argmax(-1)==p.shape[-1]).sum()),
                        vs_history_distinct=int((z['passage_id'][:,k]!=z['passage_id'][:,0]).sum()),
                        vs_target_distinct=int((z['passage_id'][:,k]!=z['passage_id'][:,1]).sum())))
    for name,values in aggregate.items():
        m=np.mean(values,axis=0)
        print(stage,name,*(f'{v:.5f}'for v in m[:6]))
    checks={key:table(folder/(key+'.csv'),dest)for key,dest in
                       (('metrics',scores),('exposure',rows),('availability',quality))}
    publish(mark,dict(stage=stage,inputs=sha(marker(stage)),source=sha(Path(__file__)),tables=checks,
                 step=STEP,seeds=list(SEEDS),utc=utc(),seconds=monotonic()-start,descriptive_only=True))


if __name__=='__main__':
    args=ArgumentParser()
    args.add_argument('stage',choices=['fit','cal'])
    run(args.parse_args().stage)
