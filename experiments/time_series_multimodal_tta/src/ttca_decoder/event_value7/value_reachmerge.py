"""Check incremental and total requests after adding a single new publication to the earlier composition."""
from value_reachtrial import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,ArgumentParser,
     STOCK,TRIAL,CLOSE,RUN,PRIMARY,PRIOR,mark,result,pick,freeze,evaluate,review_calibration,prior,
     BOTH,NO_TOPIC,NO_WORD,NEITHER,AUTO,TARGET,QUERY,FULL,SIMPLE,FIX,FIXED,REDACT,PLAIN_READ,
     DAY_AUTO,WILD,TOPIC_ONLY,EVERY,CAP,CAP_AUTO,SAME_CUE,MISSED,ALL_PROVIDERS)
import value_topicunion as joint
import value_reachtrial,value_trials


MODEL='breadthunion'
STORE=STOCK/'integration'
MAIN='full'
EQUAL='controlled'
CONTROL='automatic_controlled'
AGAINST='automatic_matched'
CROSS='automatic_last'
BODY='automatic_last_even'
HISTORIC='independent'
ORIGINAL='independent_prior'
MATCHED='same_dates'
SIMPLE_AUTO='plain_auto'
SAME='same_dates_even'


def arms():
    pairs={MAIN:(joint.MAIN,BOTH),AGAINST:(joint.PEER,FIX),CROSS:(joint.MAIN,FIX),
       HISTORIC:('budget_open',FULL),SIMPLE_AUTO:('budget_open',SIMPLE),MATCHED:(joint.PEER,DAY_AUTO),
       EQUAL:(joint.EQUAL,BOTH),CONTROL:(joint.MECHANICAL,FIX),BODY:(joint.EQUAL,FIX),
       SAME:(joint.MECHANICAL,DAY_AUTO)}
    for k in (NO_TOPIC,NO_WORD,NEITHER,AUTO,TARGET,QUERY,REDACT,PLAIN_READ,FIXED,DAY_AUTO,
              WILD,TOPIC_ONLY,EVERY,CAP,CAP_AUTO,SAME_CUE,MISSED,ALL_PROVIDERS):pairs[k]=(joint.MAIN,k)
    return pairs


def primary():
    return [','.join([MAIN,PRIOR,PRIMARY,joint.MAIN,AGAINST,CROSS,HISTORIC,SIMPLE_AUTO,ORIGINAL,
                    MATCHED,DAY_AUTO,FIXED,NO_TOPIC,NO_WORD,NEITHER,TARGET,QUERY,AUTO,WILD,EVERY,PLAIN_READ,MISSED,ALL_PROVIDERS]),
             ','.join([EQUAL,joint.EQUAL,CONTROL,BODY,SAME]),CAP+','+CAP_AUTO]


def config(s):
    return dict(source=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),trial=MODEL,
         prior=sha(mark(joint.TRIAL,s)),step=sha(mark(TRIAL,s)),associations={k:list(v)for k,v in arms().items()},
         budget=[sha(root/s/'complete.json')for root in (joint.BOOK,RUN)],
         questions=primary(),parents=[sha(Path(m.__file__))for m in (joint,value_reachtrial,value_trials)])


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
    for label in (CROSS,AGAINST,EQUAL,CONTROL,BODY):
        for k in ('previous','added','total','earlier_cells','earlier_scans','observations','size'):
            assert bill[MAIN][k]==bill[label][k]
    for label in (BODY,CONTROL,SAME):
        for k in ('news','posts'):assert bill[EQUAL][k]==bill[label][k]
    for label in (MATCHED,SAME,DAY_AUTO):
        assert bill[MAIN]['total']==bill[label]['total']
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
