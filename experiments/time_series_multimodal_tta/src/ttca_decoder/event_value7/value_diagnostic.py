"""Descriptive paired intervals for reused training calibration. Never an acceptance test."""
from value_data import (OUT,TASKS,SEEDS,read,sha,Path,digest,training,np,utc,monotonic,ArgumentParser)
from value_pairs import reference,align,save_summary,BLOCKS,REPS
from value_trials import absent,mark,pick,result
from value_panel import batch,PROMPTS,marker
from value_memory import lookup
from value_calibration import forecast,FOLDER
from value_check import metrics
from value_actions import DIR
import value_actions as action
import csv

ROOT=OUT/'diagnosis/interval'
WEIGHTS=dict(none=(1.5,0.),target=(1.25,.125),history=(1.25,.125),initial=(1.5,.25),
             different=(1.5,.125))


def calibrated(z,label):
    g,w=WEIGHTS[label]
    if label=='none':context=None
    else:context=lookup(z,np.full_like(z['pred'],PROMPTS.index(label)))
    p,a=forecast(z,g,context,w)
    return dict(p=p,pred=a)


def assemble(z,t,name,arms):
    d=action.result(t,'cal') if name=='paired'else result(name,t,'cal')
    out=dict(fixed=absent(z),sharpen=calibrated(z,'none'),
          strong_auto=calibrated(z,'target'),strong_writer=calibrated(z,'different'))
    for arm in arms:out[arm]=pick(d,arm)
    return align(z,out)


def describe(name,agent,arms):
    start=monotonic()
    dest=ROOT/name
    spec=dict(code=sha(Path(__file__)),input=sha(marker('cal')),reps=REPS,lengths=list(BLOCKS),
             tags=arms,agent=agent,prior=sha(FOLDER/'complete.json'),phase='calibration only, reused',
             values=sha(DIR/'cal/complete.json' if name=='paired'else mark(name,'cal')))
    note=dest/'complete.json'
    if note.exists():
        assert read(note)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    primary=[(agent,x)for x in ('fixed','strong_auto','sharpen')]
    secondary=[(agent,x)for x in ['strong_writer',*arms] if x!=agent]+[
            ('strong_writer','strong_auto'),('strong_writer','sharpen')]
    pack={};labels={}
    for t in TASKS:
        z=batch(t,'cal')
        labels[t]=training(t)[z['ix']]
        pack[t]=assemble(z,t,name,arms)
    result_=reference(pack,labels,primary,secondary)
    for item in result_['paired']:
        if item['task']=='equal7'and item['block']==8:
            print(item['left'],item['right'],*(round(item[f]*100,3)for f in ('f1','f1_lo','f1_hi')),
                    item['fixes'],item['harms'],round(item['mcnemar_p'],4))
    save_summary(dest,result_,spec,start)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('name')
    p.add_argument('agent')
    p.add_argument('arms',nargs='+')
    a=p.parse_args()
    assert a.agent in a.arms
    describe(a.name,a.agent,a.arms)
