"""Identical updates for all policies, including a truly independent title-only and a no-query model."""
from value_data import (OUT,SEEDS,TASKS,Path,np,read,sha,publish,save_npz,table,utc,monotonic,training,
                         ArgumentParser,defaultdict)
from value_panel import posterior
from value_views import BASE,unified,mark
from value_resid import complete,apply
from value_contrast import condition
from value_rank import bounded
from value_check import metrics,effects,brier
from value_experience import requests
from value_stop import plan
from value_trials import absent,freeze,review_calibration
import value_resid

ROOT=OUT/'catalogue/forecast_diagnostic'
VARIANTS=('base','metadata','absolute','delta','text_only','shrink')
STRENGTH=(.25,.5,1.,2.)
PRIOR=(1.,1.5)


def diagonal(p):
    return np.clip(p*(1.-p),.10,None)


def field(v,index):
    return np.take_along_axis(v,index[...,None,None].clip(min=0),axis=2)[:,:,0]


def channels(z,resid,idx):
    j=idx.clip(min=0)
    row=np.arange(idx.shape[1])
    asked=idx>=0
    issued=asked&(z['wording'][row,j]!='')
    returned=issued&(z['doc'][row,j]!='')
    baseline=resid['before'][:,:,0]
    prior=field(resid['header'],idx)
    full=field(resid['article'],idx)
    common=dict(asked=asked,observed=returned,request=np.where(issued,idx,-1))
    out=dict(base=baseline,metadata=prior,absolute=full,delta=full-baseline,
             text_only=full-prior,shrink=full-.5*baseline)
    return common,out


def adjust(z,d,available,rate,g):
    base=condition(z['p'],(g-1.)*np.log(np.maximum(z['p'],1.e-12)))
    flow=bounded(rate*d/diagonal(z['p']))
    q=condition(base,flow,available.astype(float))
    assert np.array_equal(q[~available],base[~available])
    return q,posterior(z,q)


def candidate(z,resid,idx,formula,rate,g=1.):
    record,vals=channels(z,resid,idx)
    use=record['observed']
    if formula=='base':
        record=absent(z)
        use=np.ones_like(use)
    q,a=adjust(z,vals[formula],use,rate,g)
    return dict(record,p=q,pred=a,step=use*float(rate))


def screening(t,rows):
    z,names=unified(t,'cal',('joint','experience'))
    est=apply(z,'cal')
    y=training(t)[z['ix']]
    regs=requests(z,names,'cal','reflect')
    regs['execution']=np.where(plan(z['ids'],'cal','history'),regs['history_free'],-1)
    for label,idx in regs.items():
        record,changes=channels(z,est,idx)
        for kind,d in changes.items():
            if kind=='base'and label!='target':continue
            method=label if kind!='base'else 'no_search'
            eligible=record['observed'] if kind!='base' else np.ones_like(idx,bool)
            for rate in STRENGTH:
                for g in PRIOR:
                    q,a=adjust(z,d,eligible,rate,g)
                    rows.append(dict(task=t,policy=method,kind=kind,rate=rate,prior=g,**metrics(z,y,a,q)))

def screen():
    dest=ROOT/'cal'
    tic=monotonic()
    report=dest/'complete.json'
    cfg=dict(train=sha(complete('cal')),labels='calibration only',
       data=[sha(mark('cal',v))for v in (BASE,'joint','experience')],code=sha(Path(__file__)))
    if report.exists():
        assert read(report)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    rows=[]
    for t in TASKS:
        screening(t,rows)
        print(utc(),t,len(rows),round(monotonic()-tic,1))
    grouped=defaultdict(list)
    for r in rows:
        grouped[r['policy'],r['kind'],r['prior'],r['rate']].append([r['macro_f1'],r['auroc'],r['brier']])
    report_=[]
    for (name,kind,g,rate),series in grouped.items():
        assert len(series)==len(TASKS)
        x,y,z=np.mean(series,0)
        report_.append(dict(arm=name,kind=kind,prior=g,rate=rate,f1=x,auroc=y,brier=z))
    report_.sort(key=lambda q:(-q['f1'],-q['auroc']))
    for m in VARIANTS:
        top=[v for v in report_ if v['kind']==m]
        print(m,[(q['arm'],q['prior'],q['rate'],round(q['f1']*100,3),
                round(q['auroc']*100,3))for q in top[:3]])
    logs={name:table(dest/(name+'.csv'),values)for name,values in [('grid',report_),('tasks',rows)]}
    publish(report,dict(spec=cfg,tables=logs,seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':screen()
