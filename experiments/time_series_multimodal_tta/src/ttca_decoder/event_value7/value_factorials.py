"""Equal-resource four-cell diagnostic, paired main effects and interaction on chronological calibration only."""
from value_data import TASKS,SEED,SEEDS,training,utc,read,sha,Path,np,OUT,monotonic,ArgumentParser
from value_pairs import reference,align,save_summary,REPS,BLOCKS,evaluator
from value_invoice import TRIAL,ROOTPAY,TESTS
from value_trials import mark,pick,result
from unittest.mock import patch
import value_pairs

GROUP='factor'
ARMS=tuple(GROUP+'_'+v for v in TESTS[GROUP])
COLD,COLD_W,GAIN,GAIN_W=ARMS
ORDER=((GAIN_W,COLD_W),(GAIN,COLD),(GAIN_W,GAIN),(COLD_W,COLD),
       ('direct_actor','direct_statistical'),('season_actor','season_same_service'),
       ('choice_actor','choice_plain_choice'),('direct_actor','strict'))
DIRECTIONS={'topic':(-.5,-.5,.5,.5),'language':(-.5,.5,-.5,.5),'interaction':(1.,-1.,-1.,1.)}


def cross(panel,names,count):
    scores=panel[:,[names.index(key)for key in ARMS]]
    out=[]
    for k,weights in DIRECTIONS.items():
        diff=np.einsum('ral,a->rl',scores,np.asarray(weights))
        entry=dict(effect=k)
        for j,v in enumerate(evaluator.MEAS):
            lo,hi,valid=evaluator.bounds(diff[:,j])
            entry[v]=evaluator.numeric(diff[0,j])
            entry[v+'_lo']=lo
            entry[v+'_hi']=hi
            entry[v+'_valid']=valid
        a,b,_=evaluator.bounds(diff[:,0],count)
        out.append(dict(**entry,f1_adjusted_lo=a,f1_adjusted_hi=b))
    return out


def comparisons(source,y,pairs=ORDER,blocks=BLOCKS,reps=REPS):
    retired=evaluator.record
    interaction=[]
    def record(out,t,b,panel,individual,correct):
        if not hasattr(evaluator,'ARMS'):raise ValueError('missing methods')
        retired(out,t,b,panel,individual,correct)
        for item in cross(panel,tuple(evaluator.ARMS),len(DIRECTIONS)):
            interaction.append(dict(task=t,block=b,**item))
    with patch.object(evaluator,'record',record):
        all_=reference(source,y,pairs,blocks=blocks,reps=reps)
    all_['factorial']=interaction
    return all_


def run():
    now=monotonic()
    spec=dict(stage='cal',reference=sha(mark(TRIAL,'cal')),manifest=sha(ROOTPAY/'cal/complete.json'),
        summary=sha(Path(__file__)),procedure=sha(Path(value_pairs.__file__)),seed=SEED,seeds=list(SEEDS),
        pairs=[list(v)for v in ORDER],blocks=list(BLOCKS),replicas=REPS,
        correction='three factorial contrasts and eight direct comparisons, separate families. Reused history.')
    dest=OUT/'diagnosis/interval'/TRIAL;f=dest/'complete.json'
    if f.exists():
        m=read(f)
        assert m['spec']==spec
        for v,h in m['files'].items():assert sha(dest/(v+'.csv'))==h
        return
    assert not (OUT/'frozen.json').exists()
    source={};y={};selection=list(dict.fromkeys(k for p in ORDER for k in p))
    for t in TASKS:
        d=result(TRIAL,t,'cal')
        source[t]=align(d,{k:pick(d,k)for k in selection})
        y[t]=training(t)[d['ix']]
    out=comparisons(source,y)
    for r in out['factorial']+out['paired']:
        if r['task']=='equal7'and r['block']==BLOCKS[0]:
            print(r['effect']if 'effect'in r else r['left']+' vs '+r['right'],
                  *(round(r[k]*100,4)for k in ('f1','f1_lo','f1_hi','f1_adjusted_lo','f1_adjusted_hi','auroc')),
                    r.get('fixes',''),r.get('harms',''),r.get('mcnemar_p',''))
    save_summary(dest,out,spec,now)


if __name__=='__main__':ArgumentParser().parse_args();run()
