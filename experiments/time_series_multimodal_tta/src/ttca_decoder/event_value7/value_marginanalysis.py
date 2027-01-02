"""Paired estimates with the same receipt logic and a reusable archive of label-free response innovations."""
from value_marginorder import (np,digest,sha,Path,publish,table,SEED,SEEDS,ArgumentParser,monotonic,
        read,utc,lru_cache,TASKS,CLOSE,TRIAL,PRIMARY,PRIOR,CLOUD,ARMS,PEER,EARLY,FEWER,EARLY_SAME,
        FORCE,ALWAYS,STOP_FREE,TRUST,ASSIGNMENTS,COMMON,TWO,FACTUAL,HIDDEN,BACKWARD,WORDS,RETRY,
        orders,NOTE,readback,prior,STATS,LOG,RAW,HISTORIC,BLIND,GIVE,TAKE,SPACE,LOCK)
from value_replydecision import (EXTRA,metadata,sources,source,REDACT,AFFIRM,LATE,MATCH,REFERENCE,BEFORE,
        ABOVE,BALANCED,COMBINE,REPLACE,HOLDBACK,BENCH,AUTOREPORT,freeze,mark,pick,result,strict,count,
        starting,compare,evaluate,review_calibration,STRESS,OVERRIDE,prediction,dataflow,answers as measured)
from value_replymatch import write_file
import value_replydecision,value_marginorder,value_incrementcontrol,value_trials,value_boundaryfactor as factor
from unittest.mock import patch

FOLDER=SPACE/'results'
TRANSFORMS=SPACE/'innovations'
CONTROL=(FEWER,PEER,PRIMARY,PRIOR,EARLY_SAME,EARLY,REDACT,FORCE,ALWAYS,STOP_FREE,AFFIRM,BEFORE,LATE,
              RETRY,FACTUAL,RETRY+WORDS,BACKWARD+WORDS,HIDDEN+WORDS,CLOUD,BENCH,AUTOREPORT,
              RAW,HISTORIC,BLIND,GIVE,TAKE)


def effects():
    return [','.join([TRUST,*CONTROL]),','.join((PEER,PRIMARY,HISTORIC)),','.join((LATE,HOLDBACK)),
        ','.join((MATCH,REFERENCE)),','.join((ABOVE,BENCH,BALANCED,COMBINE,REPLACE)),
        ','.join((FACTUAL,RETRY)),','.join((RETRY+WORDS,RETRY)),','.join((COMMON+TRUST,COMMON+FACTUAL,
         COMMON+RETRY+WORDS)),','.join((GIVE,PEER)),','.join((TAKE,HISTORIC))]


def marker(t,lag):return TRANSFORMS/str(lag)/(t+'.json')


def source_info(lag):
    return dict(frozen=sha(NOTE),script=sha(Path(__file__)),stage=CLOSE,lag=lag,
          inputs=sha(source(CLOSE,lag)),procedure=sha(Path(value_replydecision.__file__)),
          prior=metadata(CLOSE),seed=SEED,seeds=list(SEEDS))


def archive(t,lag):
    # Responses are used for matched offline interventions; access at deployment is limited to the reserved field.
    path=marker(t,lag);f=path.with_suffix('.npz');spec=source_info(lag)
    if path.exists():load(t,lag);return
    z=prior(t,CLOSE)
    x=measured(t,lag)
    old=original(t,lag)
    checks=[]
    target=pick(result(value_replydecision.TRIAL,t,CLOSE),LATE if lag else TRUST)
    q=target['request'][0]
    actual=prediction(z,q,x,old,'standard')[0]
    for k in ('p','pred','observed','step'):
        np.testing.assert_array_equal(target[k],actual[k])
        checks.append(k)
    write_file(f,x|dict(ids=z['ids']))
    publish(path,dict(spec=spec,file=sha(f),matched=checks,utc=utc()))


def original(t,lag):
    z=prior(t,CLOSE)
    u=result(value_replydecision.TRIAL,t,CLOSE)
    np.testing.assert_array_equal(z['ids'],u['ids'])
    return value_replydecision.orders(t)[1]


@lru_cache(14)
def load(t,lag):
    p=marker(t,lag);f=p.with_suffix('.npz');d=read(p)
    assert d['spec']==source_info(lag)and d['file']==sha(f)
    with np.load(f,allow_pickle=False)as record:r=dict(record)
    np.testing.assert_array_equal(r['ids'],prior(t,CLOSE)['ids'])
    return r


def config():
    return dict(code=sha(Path(__file__)),seeds=list(SEEDS),seed=SEED,history=sha(LOG),frozen=sha(NOTE),
        measures=sha(LOCK),base=sources(CLOSE),prior=metadata(CLOSE),comparisons=effects(),primary=TRUST,
        columns=list(TWO),sources=[[sha(marker(t,k))for k in (0,EXTRA)]for t in TASKS],
        modules=[sha(Path(v.__file__))for v in (value_marginorder,value_incrementcontrol,
                value_replydecision,value_trials,factor)])


def forecast(t,s):
    assert s==CLOSE
    raw,a=orders(t)
    g,delayed=(load(t,k)for k in (0,EXTRA))
    z=prior(t,s)
    plan=dataflow(t,z,raw,g)
    methods=starting(t,s);logs=[]
    upper={ABOVE:(BENCH,TRUST),BALANCED:(BENCH,FEWER),COMBINE:(BENCH,PEER),REPLACE:(AUTOREPORT,PEER)}
    for k in (*ARMS,*STRESS,*upper):
        parent,item=upper.get(k,(PRIMARY,k))
        base=z|dict(p=methods[parent]['p'],pred=methods[parent]['pred'])
        source_=delayed if k in (LATE,HOLDBACK)else g
        variant=OVERRIDE if k in (AFFIRM,BEFORE)else k
        d,step=prediction(base,plan[item],source_,a,variant)
        strict(base,d)
        logs.append(count(t,base,k,d,(None,None,step)))
        methods[k]=d
    for k in (FEWER,EARLY_SAME,LATE,HOLDBACK,AFFIRM,REDACT,BLIND):
        np.testing.assert_array_equal(methods[k]['asked'],methods[TRUST]['asked'])
    for k in (AFFIRM,REDACT):np.testing.assert_array_equal(methods[k]['observed'],methods[TRUST]['observed'])
    np.testing.assert_array_equal(methods[REDACT]['p'],z['p'])
    np.testing.assert_array_equal(methods[MATCH]['observed'],methods[REFERENCE]['observed'])
    ref=result(value_replydecision.TRIAL,t,s)
    np.testing.assert_array_equal(methods[HISTORIC]['p'],pick(ref,PEER)['p'])
    checks=[dict(task=t,other=k,**compare(methods[TRUST],methods[k]))for k in ARMS if k!=TRUST]
    p=FOLDER/CLOSE/(t+'.json');m=dict(rows=logs,checks=checks)
    if p.exists():assert read(p)==m
    else:publish(p,m)
    return methods


def run():
    tic=monotonic();readback()
    for t in TASKS:
        for lag in (0,EXTRA):archive(t,lag)
    f=FOLDER/CLOSE/'complete.json'
    assert sources(CLOSE)
    freeze(TRIAL,CLOSE,config(),forecast,False)
    if not f.exists():
        rows=[];checks=[];files={}
        for t in TASKS:
            p=f.parent/(t+'.json');m=read(p)
            files[t]=sha(p)
            rows+=m['rows'];checks+=m['checks']
        publish(f,dict(frozen=sha(mark(TRIAL,CLOSE)),files=files,rows=table(f.with_suffix('.csv'),rows),
             contrasts=table(f.parent/'overlap.csv',checks),seconds=monotonic()-tic,utc=utc()))
    m=read(f)
    assert m['frozen']==sha(mark(TRIAL,CLOSE))and m['rows']==sha(f.with_suffix('.csv'))
    assert m['contrasts']==sha(f.parent/'overlap.csv')
    review_calibration(TRIAL)


def components():
    with patch.multiple(factor,TRIAL=TRIAL,LEDGER=FOLDER,TOGETHER=COMMON,ORDER=TWO,
                     AVAILABILITY=('',COMMON),ANCHOR=''):factor.run()


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(CLOSE,'components','inference'))
    k=p.parse_args().stage
    if k==CLOSE:run()
    elif k=='components':components()
    else:evaluate(TRIAL,'mechanism',effects())
