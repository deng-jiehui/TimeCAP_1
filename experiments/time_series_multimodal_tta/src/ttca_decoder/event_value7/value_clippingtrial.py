"""Freeze full paired predictions before opening the repeatedly used training calibration outcomes."""
from value_clippingreceipt import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,SPEC,
    write_file,eligible,prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,
    LOW,FIRST,SECOND,THIRD,STAGES,locate,partition,timeline,price,amounts,evaluate_actions,
    deliver,TOP,correct,MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,
    choose,forecast,SEAL,new_prior,train,weights,PAID,HIDDEN,MOVED,plan,SYSTEM,parse,
    REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,prepare,write,jobs_path,done_path,REVISION,LIMIT,clean)
from value_wordwire import LABEL,HOME,TOKEN,BLOCK,INVENTORY,side
import value_wordwire,value_pairbrief,value_casequestions,value_contrastbase,value_countertopic,re
from value_clippingask import (ROOT,BACKEND,BASE,WORD,DRAFT,NEWS,ANGLES,SUGGEST,TERMS,header,subject,names,
    initial,cfg,run,subjects,query_jobs,prompt,drafts,options)
from value_airedwords import (PUBLISHED,TALK,RULES,CHANNELS,readback,checked,csr_matrix,LENGTH)
from value_assimilate import normal
from value_topicunion import PRIMARY,PRIOR
from value_actionloss import condition
import value_clippingask,value_airedwords,value_assimilate,value_actionloss
from value_clippingdesk import (REFERENCE,NAMES,PROVIDERS,MAX_TERMS,SLAB,SUPPORT,FREQUENT,UNIT,REGULAR,STOP,
    READY,desk,shelf,counts,measure,observed,menu,contrast,standard,summary,signals,strength,candidates,
    shortlist,expand,dictionary,normal,condition,data)
import value_clippingdesk
from value_clippingseed import (vectors,storage,vi,META,signature,query,REGISTER,DRAFT_ARM,BASIC,MATCH,
    AUTO,TRIAL,WIDTH,accept_topic,resolve,initial_rows,setup,cues,title_query)
import value_clippingseed,value_inquiry,value_incrementask
from value_clippingstudy import (PRIOR_FEEDBACK,DRAFTING,STATISTICAL,SEMANTIC,EXPAND,COLD,TOOLS,
    sliced,read_signal,semantic,rows,prior_feedback)
import value_clippingstudy
from value_clippingedit import (TOPIC,AUTHOR,STAGES_,NONE,FULL,POLICIES,SINGLE,TICKETS,policies)
from value_purchases import value
from value_countertest import probe,seen,ALWAYS,REDACT
from value_family import pairs,evaluate,BASE as COMPARE
from value_trials import freeze,review_calibration
from value_duelledger import CHUNK
import value_clippingedit,value_purchases,value_countertest,value_trials
from value_clippingtrade import (BIDS,HISTORY,DONE,DEFAULT,SAME,SAME_STAT,SAME_SEM,SAME_TOP,FORCE,BROAD,
      WRITERS,CONTROLS,COUNCIL,OPEN,config,market,mandate,reserve,requested)
from value_duelread import collect
import value_clippingtrade,value_duelread
from value_clippingreceipt import (BOTH_HIT,AUTO_HIT,FULL_FORCED,NOBROADCAST,NOPRESS,
    NOFORUM,ONLYTV,ONSITE,DELAYED,HEAD,NO_AUTO,EXTRA,ARMS,RECEIPTS,resolve_all,FRAMES,MARGINAL)
import value_clippingreceipt
from value_family import BASE
from value_pairs import align,save_summary,REPS,BLOCKS,evaluator
from value_data import training
from unittest.mock import patch
import value_factorials as factorial
import value_pairs,value_strongbed as past

BASES=(PRIMARY,PRIOR,MEAN,past.FULL,past.AUTO,past.INDEPENDENT,past.REAL,past.REAL_AUTO)
PAST=RECEIPTS
GROUPS={**FRAMES,**{'matched_'+k:v for k,v in MARGINAL.items()}}
MARGINS=len(GROUPS)*len(factorial.DIRECTIONS)
CROSS=factorial.cross


def primary():
    main=[PRIOR,PRIMARY,MEAN,past.FULL,past.INDEPENDENT,SAME,DEFAULT,BROAD,SEMANTIC,STATISTICAL,
          REDACT,COLD,DRAFTING,NO_WORD,NO_TOPIC,NEITHER,NOBROADCAST,SAME_STAT,SAME_TOP,SAME_SEM,
          'auto_terms','auto_auto','statistical_topic','statistical_terms','untrained_subject',
          'semantic_topic','trained_subject_cold_terms']
    out=[','.join([FULL,*main]),BOTH_HIT+','+AUTO_HIT]
    for key,v in MARGINAL.items():
        out.append(','.join([v[3],*v[:3],MEAN]))
    return out


def further():
    return [','.join([FULL,'reverse_subject','reverse_terms',FORCE,ALWAYS,FULL_FORCED,
           ONLYTV,NOFORUM,NOPRESS,ONSITE,DELAYED,HEAD]),
           ','.join([COLD,DRAFTING]),SAME+','+NO_AUTO,NOBROADCAST+','+NO_AUTO,
           ','.join([BROAD,MEAN]),','.join([ONSITE,MEAN]),','.join([DELAYED,MEAN])]


def setting(s):
    return dict(owner=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stage=s,treatments=list(ARMS),
         other=list(BASES),parent=sha(mark(past.TRIAL,s)),orders=sha(mandate(s)),controls=primary(),
         secondary=further(),cells={k:list(v)for k,v in GROUPS.items()},modules=[sha(Path(v.__file__))
            for v in (value_clippingtrade,value_clippingreceipt,value_trials,value_countertest,value_pairs,past,factorial)])


def suite(t,s):
    z=new_prior(t,s);a=requested(t,s)
    np.testing.assert_equal(z['ids'],a['ids'])
    d=result(past.TRIAL,t,s)
    u={k:pick(d,k)for k in BASES}
    for k in ('p','pred'):np.testing.assert_equal(u[MEAN][k],z[k])
    scores,rows,traces=resolve_all(t,s,z)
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
             family='paired and twelve factorial contrasts adjusted separately. History for development only.',
             code=[sha(Path(v.__file__))for v in (value_clippingreceipt,value_clippingtrade,factorial,value_pairs,evaluator)])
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
