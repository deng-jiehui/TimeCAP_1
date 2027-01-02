"""Lock and assess counterbalanced external inquiries, with and without past feedback."""
from value_inquiry import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,key,paths,marker,access,write_file,eligible,
    prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,steps,LOW,BANK,VALUES,FIRST,
    SECOND,THIRD,STAGES,UNIFORM,ONLY,CONTRAST,TWO,OPTIONS,path,locate,partition,timeline,content,
    numbers,design,learn,predict,configuration,memory)
from value_inquiry import (TOPIC,TEXT,LEVELS,SCHEME,STATS,BOTH,NO_TOPIC,NO_WORD,NEITHER,
    SHUFFLED,FLIPPED,EXTRA,PAID,HIDDEN,MOVED,prepare,write,jobs_path,done_path,vi,query,
    signature,storage,META,REVISION,LIMIT,clean,base)
from value_inquiry import (WAVE,APPEND,WAVES,DRAFT,REQUESTS,MOTIVES,folder,subjects,roster,handles,
    setup,token,config,measure,entity,fetch,rank,institution,quantitative,seal,re)
import value_inquiry,value_listorder
from value_queryscope import (amounts,bids,PREMIUM,PRIMARY,PRIOR,ALWAYS,REDACT,mark,freeze,
       result,pick,review_calibration,evaluate)
from value_replyorder import evaluate_actions
from value_countertest import probe,seen,TOP
from value_trials import absent,strict
import value_boundaryorders,value_replyorder,value_crossoptions,value_incrementbook
import value_countertest,value_trials,value_localized,value_peerfeeds,value_purchases

from value_localpay import fit_path,USABLE,library,quotes
from value_revising import (ORDERS,NOTHING,METER,TARGET,CYCLES,STATS,OUTSIDE,ALL,COST,
        key_,name,first,records,topics,ranked,PREVIOUS,finish)
import value_localpay,value_revising,value_feedbackplan

from value_localmenu import (TRIAL,ORDER,DUE,SLIPS,PAST,AHEADER,DISPUTED,ONE,SECONDARY,AGREED,EFFECTS,
      OPEN,SAME,WITHIN,SAMEQ,TOTAL,AUTO_ONLY,NEAR,RAW,FORCE,MUST,EARLY_ONLY,LATE_ONLY,SUPPLY,POOL,
      ASSIGNED,HALF,SINGLE,GAP,DELAYED,SAME_SAMPLES,AUTO_SAMPLES,OUTCOMES,ARMS,
      contents,consensus,menu,context,choose,match,pricing,decide,note,execute,orders)
import value_localmenu

from value_localread import resolve_all,CURRENT,FIXED,NO_NAME,RECOVER
import value_localread,value_wiretrial as prev
from value_family import pairs,BASE
from value_data import training
from value_pairs import align,save_summary,REPS,BLOCKS,evaluator
from unittest.mock import patch
import value_factorials as factorial
import value_pairs

GROUPS={'feedback':(NEITHER,NO_TOPIC,NO_WORD,BOTH),'generation':(COST,EXTRA,AHEADER,BOTH)}
GROUPS.update({'reviewed_feedback':tuple(CURRENT+k for k in GROUPS['feedback']),
    'reviewed_generation':(COST,CURRENT+EXTRA,CURRENT+AHEADER,FIXED),
    'mask_and_check':(BOTH,RECOVER+BOTH,NO_NAME+BOTH,FIXED)})
MARGINS=len(GROUPS)*len(factorial.DIRECTIONS)
ORIGINAL=factorial.cross


def primary():
    return [','.join([BOTH,PRIOR,PRIMARY,OPEN,SAME,WITHIN,SAMEQ,HALF,REDACT,COST,AHEADER,EXTRA,
         NEITHER,NO_TOPIC,NO_WORD,prev.LEGACY,prev.MIX,prev.INDEPENDENT,FORCE,ALWAYS]),
         SAME_SAMPLES+','+AUTO_SAMPLES,AHEADER+','+COST,EXTRA+','+COST,
         ','.join([FIXED,BOTH,RECOVER+BOTH,NO_NAME+BOTH,PRIOR,PRIMARY,OPEN,COST,prev.LEGACY,prev.MIX,
             prev.INDEPENDENT,*[CURRENT+k for k in (SAME,WITHIN,SAMEQ,HALF,REDACT,AHEADER,EXTRA,
                  NEITHER,NO_TOPIC,NO_WORD,FORCE,ALWAYS)]]),
         CURRENT+SAME_SAMPLES+','+CURRENT+AUTO_SAMPLES,
         CURRENT+AHEADER+','+COST,CURRENT+EXTRA+','+COST]


def further():
    return [','.join([BOTH,DRAFT,ONE,SECONDARY,DISPUTED,AGREED,SHUFFLED,FLIPPED,TOTAL,AUTO_ONLY,
                         NEAR,RAW,MUST,EARLY_ONLY,LATE_ONLY,SUPPLY,POOL,SINGLE,GAP,DELAYED]),
          ','.join([OPEN,PRIOR,PRIMARY,prev.LEGACY,prev.MIX]),','.join([COST,PRIMARY,OPEN]),
          ','.join([FIXED,*[CURRENT+k for k in (SHUFFLED,FLIPPED,MUST,SINGLE,GAP,DELAYED)],
                 SUPPLY,TOTAL,AUTO_ONLY]) ]


def setting(s):
    return dict(stage=s,experiment=TRIAL,seed=SEED,seeds=list(SEEDS),arms=list(ARMS),
          owner=sha(Path(__file__)),orders=sha(note(s)),nominations=sha(DUE),primary=primary(),
          secondary=further(),contrasts={k:list(v)for k,v in GROUPS.items()},
          old=[sha(mark(j,s))for j in ('topicunion','focus')]if s==CLOSE else [],
          dependencies=[sha(Path(m.__file__))for m in (value_localread,value_localmenu,value_localpay,
            value_localized,value_revising,value_feedbackplan,value_inquiry,value_listorder,value_countertest,
            value_incrementbook,value_trials,value_pairs,prev,factorial,evaluator)])


def suite(t,s):
    z=prior(t,s);d=orders(t,s)
    u=prev.older(t,z,s)
    assert set(u).isdisjoint(ARMS)
    for k in ('p','pred'):np.testing.assert_equal(u[PRIMARY][k],z[k])
    scores,rows,traces=resolve_all(t,z,d,menu()[t]['terms'])
    f=PAST/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),
             **{k:np.stack([v[k]for v in traces.values()])for k in traces[BOTH]}))
        publish(f,dict(cfg=setting(s),rows=rows,file=sha(p)))
    a=read(f)
    assert a['cfg']==setting(s)and a['file']==sha(p)and rows==a['rows']
    return u|scores


def run(s):
    if s=='details':evaluate(TRIAL,'secondary',further());return
    now=monotonic();execute(s);cfg=setting(s)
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
            for x in ORIGINAL(panel,names,MARGINS):
                yield x|dict(effect=group+'_'+x['effect'])


def contrast():
    now=monotonic()
    effects=pairs(primary())
    names=list(dict.fromkeys(name for group in effects for name in group))
    spec=dict(stage=CLOSE,trial=TRIAL,definition=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
             cells={k:list(a)for k,a in GROUPS.items()},direct=[list(v)for v in effects],base=sha(mark(TRIAL,CLOSE)),
             costs=sha(PAST/CLOSE/'complete.json'),blocks=list(BLOCKS),replicas=REPS,
             family='paired and fifteen factorial contrasts adjusted separately. History for development only.',
             code=[sha(Path(v.__file__))for v in (value_localread,value_localmenu,factorial,value_pairs,evaluator)])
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
