"""Training diagnostics for conditional evidence. No feedback from the last fifth."""
from value_data import (OUT,np,SEEDS,sha,read,publish,table,TASKS,stats,vote,training,
                            Path,monotonic,utc,ArgumentParser,defaultdict)
from value_panel import marker,batch,PROMPTS,posterior,TEXT,TITLE,modify
from value_contrast import logcontrast,condition,center
from value_check import brier
from value_increment import reward
from scipy.special import softmax

ROOT=OUT/'diagnosis/information'
EPS=1.e-10


def project(features,factors):
    return features-factors@np.linalg.lstsq(factors,features,rcond=1.e-6)[0]


def fact(z,y):
    p=z['p'].mean(0)
    n,k=p.shape
    y1=np.eye(k)[y]
    a=np.column_stack((np.ones(n),p,p**2))
    err=project(y1-p,a)
    for j,name in enumerate(PROMPTS):
        m=z[TEXT][:,j];h=z[TITLE][:,j]
        lr=logcontrast(m,h)
        zero=m[:,:-1]-(1.-m[:,[-1]])*p
        flows=dict(absolute=zero,standardized=condition(p,lr,.5)-p,heading=h[:,:-1]-(1.-h[:,[-1]])*p)
        for key,d in flows.items():
            delta=project(d,a)
            var=np.square(delta).sum()
            corr=float((delta*err).sum()/np.sqrt(EPS+var*np.square(err).sum()))
            kernel=project(d,np.column_stack((a,h)))
            extra=float((kernel*err).sum()/np.sqrt(EPS+np.square(kernel).sum()*np.square(err).sum()))
            yield dict(query=name,read=key,n=n,conditional_corr=corr,also_minus_header=extra,
                mean_move=float(np.linalg.norm(d,axis=1).mean()),variability=float(np.sqrt(var/n)),
                normal_loss=float(np.sum(np.square(d),1).mean()*.5),
                alignment=float(np.sum(d*(y1-p),1).mean()))


def counterfactual(z,y):
    values=reward(z,y)
    for j,k in enumerate(('current','smoothed','fresh')):
        p=values[:,:,j]
        a,b=p[:,2],p[:,3]
        same=(z['passage_id'][:,2]==z['passage_id'][:,3])
        yield dict(feedback=k,n=len(y),both_harm=np.sum((a<-EPS)&(b<-EPS)),
             neither_good=np.sum((a<=EPS)&(b<=EPS)),only_first=np.sum((a>EPS)&(b<=EPS)),
             only_second=np.sum((a<=EPS)&(b>EPS)),both_good=np.sum((a>EPS)&(b>EPS)),
             tied=np.sum(abs(a-b)<=EPS),same_passage=np.sum(same),
             oppose=np.sum((a*b<0)&(abs(a)>EPS)&(abs(b)>EPS)),isolated=np.sum(~same &(np.abs(a-b)>EPS)))


def run(stage):
    dest=ROOT/stage
    target=dest/'complete.json'
    ref=dict(panel=sha(marker(stage)),source=sha(Path(__file__)))
    if target.exists():
        assert read(target)['spec']==ref
        return
    t0=monotonic();info=[];cost=[]
    assert not (OUT/'frozen.json').exists()
    for t in TASKS:
        z=batch(t,stage)
        y=training(t)[z['ix']]
        parts=[dict(task=t,**r)for r in fact(z,y)]
        rows=[dict(task=t,**r)for r in counterfactual(z,y)]
        print(t,'raw',*(round(r['conditional_corr'],3)for r in parts if r['read']=='absolute'),
                  'adjusted',*(round(r['also_minus_header'],3)for r in parts if r['read']=='standardized'))
        info+=parts;cost+=rows
    for k in ('current','smoothed','fresh'):
        print(k,{field:sum(r[field]for r in cost if r['feedback']==k) for field in cost[0]if field not in ('task','feedback')})
    saved={k:table(dest/(k+'.csv'),v)for k,v in [('statistics',info),('overlap',cost)]}
    publish(target,dict(spec=ref,files=saved,seconds=monotonic()-t0,utc=utc(),descriptive_only=True))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','fit'))
    run(p.parse_args().stage)
