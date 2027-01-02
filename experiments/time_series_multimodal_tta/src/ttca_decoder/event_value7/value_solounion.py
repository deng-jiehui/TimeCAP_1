"""Is the lone result worth the extra purchase on top of the unchanged combined workflow?"""
from value_solotrial import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,ArgumentParser,
    DESK,BASE,EXPANDED,PANELS,TRAINING,map_,lookup,learned,prepare_,booked,notice,STUDY,main,secondary,
    DAY,EVENT,ONLY,DATE,AGENT,BENCH,AUTO_DAY,AUTO_EVENT,AUTO_ISSUER,ORIG,STAY,CLOCK,ALL,
    DRAFT_,FIXED,EARLY_ONLY,NO_REF,PRUNED,ACTIONS,PROBES,ARMS,EXACT,FOCUS,
    SHUFFLED,FLIPPED,BOTH,NO_TOPIC,NO_WORD,NEITHER,TRIAL,CLOSE,PRIMARY,PRIOR,REDACT,ALWAYS,
    starting,strict,mark,freeze,review_calibration,evaluate,result,pick,write_file,
    combine,prior,eligible,infer,probe,seen,TOP)
import value_soloarchive,value_soloorders,value_trials,value_gaugetrial,value_countertest

from value_solotrial import RUN
from value_gaugeunion import amount
import value_topicunion as joint
import value_solotrial,value_gaugeunion as older_


MODEL='solointegration'
STORE=DESK/'integration'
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
ONE='original_single'
REUSE='original_matched'
EXACT_DAY='original_day'
PAIRS='original_pairs'


def arms():
    pairs={MAIN:(joint.MAIN,AGENT),AGAINST:(joint.PEER,AUTO_DAY),CROSS:(joint.MAIN,AUTO_DAY),
       HISTORIC:('budget_open',BENCH),SAME_EVENT:(joint.PEER,AUTO_EVENT),MATCHED:(joint.MAIN,AUTO_EVENT),
       EQUAL:(joint.EQUAL,AGENT),CONTROL:(joint.MECHANICAL,AUTO_DAY),BODY:(joint.EQUAL,AUTO_DAY),
       QUERY:(joint.EQUAL,AUTO_EVENT),REUSE:(joint.PEER,DAY),EXACT_DAY:(joint.MAIN,DAY)}
    for v in (NO_TOPIC,NO_WORD,NEITHER,DRAFT_,FIXED,SHUFFLED,FLIPPED,AUTO_ISSUER):pairs[v]=(joint.MAIN,v)
    return pairs


def primary():
    return [','.join([MAIN,PRIOR,PRIMARY,joint.MAIN,AGAINST,CROSS,HISTORIC,ORIGINAL,SAME_EVENT,
                      MATCHED,AUTO_ISSUER,ONE,PAIRS,NO_TOPIC,NO_WORD,NEITHER]),
            ','.join([EQUAL,joint.EQUAL,CONTROL,BODY,QUERY]),','.join([ONE,REUSE,EXACT_DAY,joint.MAIN])]


def config(s):
    return dict(source=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),trial=MODEL,
         prior=sha(mark(joint.TRIAL,s)),step=sha(mark(STUDY,s)),associations={k:list(v)for k,v in arms().items()},
         original=sha(mark(older_.MODEL,s)),budget=[sha(root/s/'complete.json')for root in (joint.BOOK,RUN)],
         questions=primary(),parents=[sha(Path(m.__file__))for m in (joint,older_,value_solotrial,value_trials)])


def suite(t,s):
    x=result(joint.TRIAL,t,s);y=result(STUDY,t,s);prev=result(older_.MODEL,t,s)
    for g in (prev,y):
        for key_ in ('ids','times','ix'):np.testing.assert_equal(x[key_],g[key_])
    z=prior(t,s)
    for g in (x,y):
        for k in ('p','pred'):np.testing.assert_equal(pick(g,PRIMARY)[k],z[k])
    out={k:pick(x,k)for k in (PRIOR,PRIMARY,joint.MAIN,joint.EQUAL,joint.PEER,joint.MECHANICAL)}
    out[ORIGINAL]=pick(x,'budget_open')
    out[PAIRS]=pick(prev,older_.MAIN)
    out[ONE]=pick(prev,older_.ONE)
    older=read(joint.BOOK/s/(t+'.json'))
    latest={r['arm']:r for r in read(RUN/s/(t+'.json'))['rows']}
    for key in ('p','pred'):
        np.testing.assert_equal(pick(y,DATE)[key],pick(y,ORIG+DATE)[key])
    bill={ONE:amount(t,ONE,older[joint.MAIN],latest[DATE],out[ONE],out[joint.MAIN],pick(y,DATE))}
    for label,(before,new)in arms().items():
        left=pick(x,before);right=pick(y,new)
        assert older[before]['n']==latest[new]['n']==len(z['ids'])
        v=joint.combine(z,left,right)
        out[label]=v
        bill[label]=amount(t,label,older[before],latest[new],v,left,right)
    for ref,labels in ((MAIN,(CROSS,AGAINST,SAME_EVENT,MATCHED,EQUAL,CONTROL,BODY,QUERY,AUTO_ISSUER)),
                       (ONE,(REUSE,EXACT_DAY))):
        for label in labels:
            for k in ('previous','added','total','earlier_cells','earlier_scans','observations','size'):
                assert bill[ref][k]==bill[label][k]
    for label in (BODY,CONTROL,QUERY):
        for k in ('news','posts'):assert bill[EQUAL][k]==bill[label][k]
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
