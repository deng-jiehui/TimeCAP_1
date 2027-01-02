"""Integrate the new sensor comparison with a previously evaluated, frozen combination.
Only use the incremental intervention to reason about the value of the new queries.
"""
from value_gaugetrial import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,H,MINUTE,write_file,
    SPEC,WEATHER,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,aligned,stop,
    fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare,empirical,unique_past,UNIT,K,TRAINED,MISPAIRED,AVERAGE,AXES,EPS,
    note,model,query,statements,order,combinations,permutations,pair,infer,trial_readings,evaluate_actions,ask_price,
    weights,value,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,LEVELS,FACTOR,BOTH,reserve_force,TOP,probe,seen,
    history,features,path,feed,numeric,sync,expit)
from value_casebook import CONTRACT,frequency
import value_witnessmodel,value_witnesssync,value_witnessask,value_actionloss,value_casereturn
import value_casebooks,value_casequestions,value_incrementask,value_casebook,value_countertest,value_trials
from value_gaugetape import ROOT,VAULT,MONITORS,PAIRS,marker,asset,monitor
import value_gaugetape
from value_gaugeask import (DRAFT,SENT,ROUTES,TAG,OBSERVED,BASIC,PLAIN,TASK,EXACT,question,
      compose,queries,strings,encode,canon,ranking,resolve,index,initial)
import value_gaugeask
from value_actionloss import control,normal,shift,fit_step
import value_assimilate
from value_gaugeread import (RESIDUAL,FOCUS,REFERENCE,AVERAGED,SUBTRACT,MOVES,CHUNK,key,case,ranked,canonical,
    executable,slice_rows,match_support,readings,forecast,split,batches_)
import value_gaugeread
from value_gaugescore import (OLDER,CHECK,COLS,universe,unique,draft,previous,ordered)
import value_gaugescore
from value_gaugeupdate import UPDATE,CHECKED,RESULTS,INDEX,topics,saved,updated
import value_gaugeupdate
from value_gaugefit import (ARCHIVE,MEMORY,PROGRAMS,TRAINED_ON,AUTO,HISTORY,EQUAL_SIZE,
       ABSENT,RESET,NO_FEEDBACK,NO_QUESTION,NO_PHRASE,TITLE,CLASS,FLIP,TOOLS,COUPLED,PRICE,
       lists,programs,ledger,earned,reward)
import value_gaugefit,value_caseorders
from value_gaugeorders import (TRIAL,DIR,MANDATORY,POSSIBLE,EXCESS,UNCENSORED,SAME,OPTIONAL,TOP_MATCH,
    FOCAL_MATCH,OBJECT_MATCH,SIMPLE,SIMPLE_DAY,LIMITED,STRICT,PINNED,VERSIONS,COPIES,LABELS,
    main,additional,meta,register,commands)
import value_gaugeorders
from value_gaugetrial import RUN
import value_topicunion as joint
import value_gaugetrial

MODEL='gaugeintegration'
STORE=ROOT/'integration'
MAIN='full'
EQUAL='controlled'
CONTROL='automatic_controlled'
AGAINST='automatic'
CROSS='same_day_only'
BODY='controlled_same_day'
HISTORIC='independent'
ORIGINAL='independent_prior'
SAME_EVENT='automatic_reports'
MATCHED='same_topic_only'
QUERY='controlled_same_topic'
NO_REF='controlled_one_source'
SHUFFLE='misassigned'
ONE='one_source'
CALLED='check_reference'
FACTOR_=(NO_TOPIC,NO_WORD,NEITHER)


def arms():
    pairs={MAIN:(joint.MAIN,BOTH),AGAINST:(joint.PEER,SAME),CROSS:(joint.MAIN,SAME),
       HISTORIC:('budget_open',AUTO),SAME_EVENT:(joint.PEER,TOP_MATCH),MATCHED:(joint.MAIN,TOP_MATCH),
       EQUAL:(joint.EQUAL,BOTH),CONTROL:(joint.MECHANICAL,SAME),BODY:(joint.EQUAL,SAME),
       QUERY:(joint.EQUAL,TOP_MATCH),NO_REF:(joint.EQUAL,FOCUS),SHUFFLE:(joint.MAIN,MISPAIRED),
       ONE:(joint.MAIN,FOCUS),CALLED:(joint.MAIN,FOCAL_MATCH)}
    for v in (*FACTOR_,FIRST,TITLE,ABSENT,REDACT,FLIP,ALWAYS):pairs[v]=(joint.MAIN,v)
    return pairs


def primary():
    return [','.join([MAIN,PRIOR,PRIMARY,joint.MAIN,AGAINST,CROSS,HISTORIC,ORIGINAL,SAME_EVENT,
                      MATCHED,ONE,CALLED,NO_TOPIC,NO_WORD,NEITHER]),
            ','.join([EQUAL,joint.EQUAL,CONTROL,BODY,QUERY,NO_REF])]


def config(s):
    return dict(source=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),trial=MODEL,
         prior=sha(mark(joint.TRIAL,s)),step=sha(mark(TRIAL,s)),associations={k:list(v)for k,v in arms().items()},
         budget=[sha(root/s/'complete.json')for root in (joint.BOOK,RUN)],
         questions=primary(),parents=[sha(Path(m.__file__))for m in (joint,value_gaugetrial,value_trials)])


def amount(t,name,l,r,v,left,right):
    return dict(task=t,arm=name,earlier=l['arm'],step=r['arm'],n=l['n'],previous=l['total'],
        added=r['paid'],total=l['total']+r['paid'],news=l['news'],posts=l['posts'],
        earlier_cells=l['cells'],earlier_scans=l['scans'],observations=r['got'],size=r['scans'],
        missing=r['failed'],modified=int(np.any(v['p']!=left['p'],axis=(0,2)).sum()),
        changed=int(np.any(v['pred']!=left['pred'],axis=0).sum()))


def suite(t,s):
    x=result(joint.TRIAL,t,s);y=result(TRIAL,t,s)
    for key_ in ('ids','times','ix'):np.testing.assert_equal(x[key_],y[key_])
    z=prior(t,s)
    for g in (x,y):
        for k in ('p','pred'):np.testing.assert_equal(pick(g,PRIMARY)[k],z[k])
    out={k:pick(x,k)for k in (PRIOR,PRIMARY,joint.MAIN,joint.EQUAL,joint.PEER,joint.MECHANICAL)}
    out[ORIGINAL]=pick(x,'budget_open')
    older=read(joint.BOOK/s/(t+'.json'))
    latest={r['arm']:r for r in read(RUN/s/(t+'.json'))['rows']}
    bill={}
    for label,(before,new)in arms().items():
        left=pick(x,before);right=pick(y,new)
        assert older[before]['n']==latest[new]['n']==len(z['ids'])
        v=joint.combine(z,left,right)
        out[label]=v
        bill[label]=amount(t,label,older[before],latest[new],v,left,right)
    for label in (CROSS,AGAINST,SAME_EVENT,MATCHED,EQUAL,CONTROL,BODY,QUERY,NO_REF,CALLED,ONE):
        for k in ('previous','added','total','earlier_cells','earlier_scans','observations','size'):
            assert bill[MAIN][k]==bill[label][k]
    for label in (BODY,CONTROL,QUERY,NO_REF):
        for k in ('news','posts'):assert bill[EQUAL][k]==bill[label][k]
    for v in ('p','pred'):np.testing.assert_equal(out[REDACT][v],out[joint.MAIN][v])
    f=STORE/s/(t+'.json')
    if not f.exists():publish(f,bill)
    assert read(f)==bill
    return out


def run(s):
    if s=='compare':evaluate(MODEL,'paired',primary());return
    tic=monotonic();spec=config(s)
    freeze(MODEL,s,spec,suite,False)
    f=STORE/s/'complete.json'
    if not f.exists():
        rows=[x for t in TASKS for x in read(f.parent/(t+'.json')).values()]
        publish(f,dict(cfg=spec,predictions=sha(mark(MODEL,s)),table=table(f.with_suffix('.csv'),rows),
                utc=utc(),seconds=monotonic()-tic))
    b=read(f)
    assert spec==b['cfg']and b['predictions']==sha(mark(MODEL,s))and b['table']==sha(f.with_suffix('.csv'))
    if s==CLOSE:review_calibration(MODEL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review','compare'))
    run(p.parse_args().stage)
