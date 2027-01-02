"""Does a verified question add value on top of prior autonomous and prior automatic decisions?"""
from value_crossevaluate import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,ArgumentParser,
     WORK,TRIAL,CLOSE,RUN,PRIMARY,PRIOR,mark,result,pick,freeze,evaluate,review_calibration,prior,
     BOTH,NO_TOPIC,NO_WORD,NEITHER,AUTO,TARGET,QUERY,FULL,SIMPLE,BUDGET,EVENT,SOURCE,REDACT,DIRECT_READ,
     TITLE,TERMS,SEARCH_ONLY,LETTERS,CLASS)
import value_topicunion as joint
from value_gaugeunion import amount
import value_gaugeunion,value_crossevaluate,value_trials


MODEL='crossintegration'
STORE=WORK/'integration'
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
QUERIED='controlled_same_topic'
FOLLOW='controlled_same_document'
SAME='controlled_service'
SIMPLE_AUTO='plain_auto'


def arms():
    pairs={MAIN:(joint.MAIN,BOTH),AGAINST:(joint.PEER,BUDGET),CROSS:(joint.MAIN,BUDGET),
       HISTORIC:('budget_open',FULL),SIMPLE_AUTO:('budget_open',SIMPLE),SAME_EVENT:(joint.PEER,EVENT),
       MATCHED:(joint.MAIN,EVENT),EQUAL:(joint.EQUAL,BOTH),CONTROL:(joint.MECHANICAL,BUDGET),
       BODY:(joint.EQUAL,BUDGET),QUERIED:(joint.EQUAL,EVENT),FOLLOW:(joint.EQUAL,SOURCE),
       SAME:(joint.EQUAL,CLASS)}
    for k in (NO_TOPIC,NO_WORD,NEITHER,TITLE,TERMS,AUTO,TARGET,QUERY,REDACT,DIRECT_READ,
               SOURCE,CLASS,SEARCH_ONLY,LETTERS):pairs[k]=(joint.MAIN,k)
    return pairs


def primary():
    return [','.join([MAIN,PRIOR,PRIMARY,joint.MAIN,AGAINST,CROSS,HISTORIC,SIMPLE_AUTO,ORIGINAL,
                    MATCHED,SOURCE,CLASS,NO_TOPIC,NO_WORD,NEITHER,TARGET,QUERY,AUTO,TITLE,TERMS]),
             ','.join([EQUAL,joint.EQUAL,CONTROL,BODY,QUERIED,FOLLOW,SAME])]


def config(s):
    return dict(source=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),trial=MODEL,
         prior=sha(mark(joint.TRIAL,s)),step=sha(mark(TRIAL,s)),associations={k:list(v)for k,v in arms().items()},
         budget=[sha(root/s/'complete.json')for root in (joint.BOOK,RUN)],
         questions=primary(),parents=[sha(Path(m.__file__))for m in (joint,value_gaugeunion,value_crossevaluate,value_trials)])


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
    for label in (CROSS,AGAINST,SAME_EVENT,MATCHED,EQUAL,CONTROL,BODY,QUERIED,FOLLOW,SAME,SOURCE,CLASS):
        for k in ('previous','added','total','earlier_cells','earlier_scans','observations','size'):
            assert bill[MAIN][k]==bill[label][k]
    for label in (BODY,CONTROL,QUERIED,FOLLOW,SAME):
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
