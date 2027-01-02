"""Which comparisons paid for themselves beyond automatic reports? Calibration labels only."""
from value_duelorders import (OUT,Path,SEED,SEEDS,TASKS,np,read,sha,publish,table,utc,monotonic,
    lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,write_file,eligible,prior,
    MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,THIRD,source,MEAN,ADDED,mark,result,pick,absent,
    strict,posterior,choose,forecast,locate,ROOT,CACHE_,SEAL,venues,new_prior,train,options,view,compare,
    END,ledger,infer,BOTH,NO_TOPIC,NO_WORD,NEITHER,FACTOR,WORK,CLOSED,RESULT,completed,finish,RECOVERY,
    UPFRONT,BLOCK,TAG,repairs,revised,PILOT,WRITER,HEADER,RANK,probe,seen,TOP,ALWAYS,REDACT,pairs,
    evaluate,freeze,review_calibration,PRIMARY,PRIOR,STUDY,ORDERS,SCORES,AUTO,SAME,CONTRACT,QUANTITY,
    FORCE,UNCAPPED,RECEIVED,OTHER,LATE,LENIENT,ORIGINAL,FOLLOW,MAIN,FULL,PRE,MODES,ASSIGNED,CHECKS,
    ARMS,setup,strategies,terms,slip,rules,reserve,booked)
import value_duelorders,value_duelledger,value_contrastbase,value_countertest,value_trials

from value_duelread import resolve
from value_family import BASE
from value_pairs import align,save_summary,REPS,BLOCKS,evaluator
from value_data import training
from unittest.mock import patch
import value_duelread,value_factorials as factorial
import value_pairs,value_strongbed as past

BASES=(PRIMARY,PRIOR,MEAN,past.FULL,past.AUTO,past.INDEPENDENT,past.REAL,past.REAL_AUTO)
TRIAL=STUDY
PAST=SCORES
GROUPS={}
for pre in ('',BLOCK,TAG):
    GROUPS[pre+'feedback']=tuple(pre+x for x in (NEITHER,NO_TOPIC,NO_WORD,BOTH))
    GROUPS[pre+'generated']=tuple(pre+x for x in (RANK,WRITER,HEADER,BOTH))
# For the final four-cell comparison, topic = training exploration, language = tool repair.
GROUPS['probe_and_repair']=(BOTH,ORIGINAL,FOLLOW,MAIN)
MARGINS=len(GROUPS)*len(factorial.DIRECTIONS)
CROSS=factorial.cross


def primary():
    q=[','.join([BOTH,PRIOR,PRIMARY,MEAN,AUTO,ORIGINAL]),FOLLOW+','+BOTH,
       ','.join([MAIN,FOLLOW,BOTH,ORIGINAL,past.FULL,past.AUTO,past.REAL,past.INDEPENDENT]),
       AUTO+','+MEAN]
    for pre in ('',BLOCK,TAG):
        k=pre+BOTH
        fields=(SAME,CONTRACT,QUANTITY,RANK,HEADER,WRITER,NEITHER,NO_TOPIC,NO_WORD,REDACT,PILOT)
        targets=[pre+v for v in fields]
        if pre:targets.extend([PRIOR,PRIMARY,MEAN,AUTO])
        q.extend([','.join([k,*targets]),pre+RECEIVED+','+pre+OTHER])
    return q


def further():
    return [','.join([x+BOTH]+[x+v for v in (FORCE,ALWAYS,UNCAPPED,LATE,LENIENT,'misplaced_topic',
          'misplaced_words')])for x in ('',BLOCK,TAG)]+[TAG+RANK+','+AUTO,TAG+UNCAPPED+','+AUTO]


def setting(s):
    return dict(owner=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stage=s,treatments=list(ARMS),
         other=list(BASES),parent=sha(mark(past.TRIAL,s)),orders=sha(slip(s)),controls=primary(),
         secondary=further(),cells={k:list(v)for k,v in GROUPS.items()},modules=[sha(Path(v.__file__))
            for v in (value_duelorders,value_duelread,value_trials,value_countertest,value_pairs,past,factorial)])


def suite(t,s):
    z=new_prior(t,s);a=booked(t,s)
    np.testing.assert_equal(z['ids'],a['ids'])
    d=result(past.TRIAL,t,s)
    u={k:pick(d,k)for k in BASES}
    for k in ('p','pred'):np.testing.assert_equal(u[MEAN][k],z[k])
    scores,rows,traces=resolve(t,z,a)
    assert set(scores)==set(ARMS)and not set(scores).intersection(u)
    f=PAST/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),
             **{k:np.stack([v[k]for v in traces.values()])for k in traces[BOTH]}))
        publish(f,dict(cfg=setting(s),rows=rows,file=sha(p)))
    b=read(f)
    assert b['cfg']==setting(s)and b['file']==sha(p)and b['rows']==rows
    return u|scores


def run(s):
    if s=='details':evaluate(TRIAL,'secondary',further());return
    now=monotonic();reserve(s);cfg=setting(s)
    assert len(set(ARMS))==len(ARMS)
    pairs(primary());pairs(further())
    freeze(TRIAL,s,cfg,suite,False)
    f=PAST/s/'complete.json';rows=[];files={}
    for t in TASKS:
        path_=f.parent/(t+'.json');m=read(path_)
        assert m['cfg']==cfg and m['file']==sha(path_.with_suffix('.npz'))
        files[t]=sha(path_);rows+=m['rows']
    if not f.exists():
        publish(f,dict(cfg=cfg,files=files,trial=sha(mark(TRIAL,s)),table=table(f.with_suffix('.csv'),rows),
                 seconds=monotonic()-now,utc=utc()))
    v=read(f)
    assert v['cfg']==cfg and files==v['files']and sha(mark(TRIAL,s))==v['trial']
    assert sha(f.with_suffix('.csv'))==v['table']
    if s==CLOSE:review_calibration(TRIAL)


def joint(panel,names,count):
    for group,labels in GROUPS.items():
        with patch.object(factorial,'ARMS',labels):
            for x in CROSS(panel,names,MARGINS):
                yield x|dict(effect=group+'_'+x['effect'])


def contrast():
    now=monotonic()
    effects=pairs(primary())
    names=list(dict.fromkeys(name for group in effects for name in group))
    spec=dict(stage=CLOSE,trial=TRIAL,definition=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
             cells={k:list(a)for k,a in GROUPS.items()},direct=[list(v)for v in effects],base=sha(mark(TRIAL,CLOSE)),
             costs=sha(PAST/CLOSE/'complete.json'),blocks=list(BLOCKS),replicas=REPS,
             family='paired and twenty-one factorial contrasts adjusted separately. History for development only.',
             code=[sha(Path(v.__file__))for v in (value_duelread,value_duelorders,factorial,value_pairs,evaluator)])
    stage=BASE/TRIAL/'factor';f=stage/'complete.json'
    if f.exists():
        t=read(f);assert t['spec']==spec
        for k,v in t['files'].items():assert sha(stage/(k+'.csv'))==v
        return
    assert not (OUT/'frozen.json').exists()
    arrays={};targets={}
    for task in TASKS:
        data=result(TRIAL,task,CLOSE)
        arrays[task]=align(data,{n:pick(data,n)for n in names})
        targets[task]=training(task)[data['ix']]
    with patch.object(factorial,'cross',joint):
        summary=factorial.comparisons(arrays,targets,pairs=effects)
    for r in summary['factorial']+summary['paired']:
        if r['block']==BLOCKS[0] and r['task']=='equal7':
            label=r['effect']if 'effect'in r else r['left']+' '+r['right']
            print(label,*(round(r[k]*100,4)for k in ('f1','f1_lo','f1_hi','f1_adjusted_lo','f1_adjusted_hi','auroc')),
                  r.get('fixes',''),r.get('harms',''),r.get('mcnemar_p',''))
    save_summary(stage,summary,spec,now)



if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=(CLOSE,'review','factor','details'))
    s=p.parse_args().stage
    if s=='factor':contrast()
    else:run(s)
