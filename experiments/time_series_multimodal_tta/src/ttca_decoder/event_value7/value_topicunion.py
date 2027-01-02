"""Compose two frozen search policies on the identical prior without twice charging the same log-odds support."""
from value_topicvalue import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,Counter,defaultdict,digest,CLOSE,TRUE,ABSENT,SHIFT,PLAIN,prior,STUDY,LAUNCH,DIRECT,
    AUTO,LEARNED,OPEN_ONLY,TERM,QUESTION,PAIR,CROSS,PRIMARY,PRIOR,BENCH,AUTOREPORT,COMP,ALWAYS,REDACT,
    strict,absent,mark,freeze,review_calibration,evaluate,TRIAL as MODEL,STOCK,FORCED,SAME)
from value_trials import result,pick,posterior
from value_data import OUT
from scipy.special import softmax
import csv
import value_topicvalue,value_tworeceipts,value_trials

TRIAL='topicunion'
BOOK=STUDY/'union'
ORIGINAL=OUT/'testimony'/'accounting'/'both'/'initial'
AGENT='open_aa'
AUTO2='open_mm'
DELIVERED='even_aa'
BALANCED='even_mm'
MAIN='joint'
EQUAL='equal'
PEER='joint_matched'
MECHANICAL='equal_matched'
DEFAULT='envelope'
REPLACE='fallback'
UNPROTECTED='additive'
CONTROL='hold_conflict'


def combinations():
    trials={MAIN:(AGENT,TRUE),PEER:(AUTO2,PAIR),EQUAL:(DELIVERED,TRUE),MECHANICAL:(BALANCED,PAIR),
      'early_auto':(AUTO2,TRUE),'early_auto_even':(BALANCED,TRUE),'late_auto':(AGENT,PAIR),
      'late_auto_even':(DELIVERED,PAIR),'budget_open':(AUTO2,AUTO),'service_open':(AUTO2,SAME)}
    for k in (TERM,QUESTION,ABSENT,SHIFT,PLAIN,LAUNCH,TRUE+DIRECT,LEARNED,ALWAYS,FORCED,OPEN_ONLY,REDACT):
        trials[k]=(AGENT,k)
    for k in ('open_ma','open_am','open_oa','open_ar','open_ax','open_au','open_aa_unique','even_oa'):
        trials[k+'_final']=(k,TRUE)
    for k in (REPLACE,CONTROL,UNPROTECTED):
        trials[k]=(AGENT,TRUE,k);trials[k+'_auto']=(AUTO2,PAIR,k)
    return trials


def questions():
    return ['joint,routine,strict,joint_matched,open_aa,late_auto,budget_open','equal,equal_matched,even_aa,late_auto_even']


def mechanism():
    return [','.join([MAIN,TERM,QUESTION,PLAIN,ABSENT,SHIFT,LAUNCH,TRUE+DIRECT,OPEN_ONLY,
        ALWAYS,FORCED,'early_auto','open_oa_final','open_ar_final','open_ax_final','open_au_final',
        UNPROTECTED,REPLACE,CONTROL]),TERM+','+QUESTION,
       *[k+','+k+'_auto'for k in (REPLACE,CONTROL,UNPROTECTED)]]


def merge(p,x,y,kind=DEFAULT):
    assert kind in (DEFAULT,REPLACE,UNPROTECTED,CONTROL)
    assert np.min(p)>0 and np.min(x)>0 and np.min(y)>0 and p.shape==x.shape==y.shape
    left=np.any(x!=p,axis=-1);right=np.any(y!=p,axis=-1)
    output=np.where(left[...,None],x,y)
    if kind==REPLACE:return output
    both=left&right
    if not np.any(both):return output
    base=np.log(p[both])
    def effect(a):
        z=np.log(a[both])-base
        return z-z.mean(-1,keepdims=True)
    a,b=effect(x),effect(y)
    if kind==UNPROTECTED:d=a+b
    else:
        # Same sign: use the longer step. Opposed signs: subtract the weaker step.
        d=np.maximum(np.maximum(a,b),0.)+np.minimum(np.minimum(a,b),0.)
    adjusted=softmax(base+d,axis=-1)
    if kind!=UNPROTECTED:
        prev=(x[both]==y[both]).all(-1)|(d==a).all(-1)
        nxt=(d==b).all(-1)
        adjusted[nxt]=y[both][nxt]
        adjusted[prev]=x[both][prev]
    if kind==CONTROL:
        conflict=(a*b).sum(-1)<0
        adjusted[conflict]=p[both][conflict]
    output[both]=adjusted
    return output


def combine(z,left,right,kind=DEFAULT):
    p=merge(z['p'],left['p'],right['p'],kind)
    u=z|dict(p=left['p'],pred=left['pred'])
    d=dict(p=p,pred=posterior(z,p),step=np.max(abs(p-left['p']),axis=-1))
    d.update({k:right[k]for k in ('request','asked','observed')})
    strict(u,d)
    return d


def inputs(s):
    a=ORIGINAL/s/'complete.json';b=STOCK/s/'counts.json'
    f=read(a);g=read(b)
    assert sha(mark(COMP,s))==f['digest']and sha(mark(MODEL,s))==g['predictions']
    assert sha(a.with_suffix('.csv'))==f['costs']and sha(b.with_suffix('.csv'))==g['table']
    return a,b


@lru_cache(2)
def logs(s):
    def rows(f):
        with f.with_suffix('.csv').open()as w:return {(r['task'],r['arm']):r for r in csv.DictReader(w)}
    return tuple(map(rows,inputs(s)))


def budget(t,s,k,params,z,x,y,joint):
    prior_,last=logs(s)
    a,b=params[:2];l=prior_[t,a];r=last[t,b]
    def update(v):return np.any(v['p']!=z['p'],axis=(0,2))
    both=update(x)&update(y)
    flip=(joint['pred']!=x['pred']).any(0)
    new=(joint['p']!=x['p']).any((0,2))
    assert np.all(~new|update(y))and not np.any(flip&~new)
    assert int(l['n'])==int(r['n'])==len(both)
    return dict(task=t,arm=k,earlier=a,last=b,n=len(both),base=int(l['baseline']),
       initial=int(l['first'])+int(l['second']),more=int(r['requests']),
       total=int(l['calls'])+int(r['requests']),news=int(l['total_reports']),posts=int(l['first_posts']),
       scans=int(r['rows']),words=int(r['words']),cells=int(r['reads']),miss=int(r['missing']),
       overlap=int(both.sum()),modified=int(new.sum()),hard=int(flip.sum()))


def forecast(t,s):
    a=result(COMP,t,s);b=result(MODEL,t,s)
    for k in ('times','ids','ix'):np.testing.assert_array_equal(a[k],b[k])
    z=prior(t,s)
    np.testing.assert_array_equal(z['ids'],a['ids'])
    for k in ('p','pred'):
        for d in (a,b):np.testing.assert_array_equal(pick(d,PRIMARY)[k],z[k])
    arms={k:pick(a,k)for k in (PRIOR,PRIMARY,AGENT,AUTO2,DELIVERED,BALANCED)}
    arms['single']=pick(b,TRUE)
    costs={}
    for k,params in combinations().items():
        m,n,*mode=params
        x=pick(a,m);y=pick(b,n)
        arms[k]=combine(z,x,y,*mode)
        costs[k]=budget(t,s,k,params,z,x,y,arms[k])
    np.testing.assert_array_equal(arms[REDACT]['p'],arms[AGENT]['p'])
    for k in (PEER,MECHANICAL,EQUAL,'late_auto','early_auto',TERM,QUESTION):
        for name in ('total','base','initial','more','scans','words','cells'):
            assert costs[k][name]==costs[MAIN][name]
    for name in ('news','posts'):assert costs[EQUAL][name]==costs[MECHANICAL][name]
    f=BOOK/s/(t+'.json')
    if not f.exists():publish(f,costs)
    assert read(f)==costs
    return arms


def spec(s):
    return dict(seed=SEED,seeds=list(SEEDS),name=TRIAL,stage=s,script=sha(Path(__file__)),
                costs=[sha(p)for p in inputs(s)],comparisons=questions(),diagnostic=mechanism(),
                variants={k:list(v)for k,v in combinations().items()},
                parents=[sha(Path(m.__file__))for m in (value_topicvalue,value_tworeceipts,value_trials)])


def execute(s):
    if s=='contrast':evaluate(TRIAL,'contrasts',questions());return
    if s=='diagnose':evaluate(TRIAL,'mechanism',mechanism());return
    tic=monotonic()
    freeze(TRIAL,s,spec(s),forecast,False)
    f=BOOK/s/'complete.json'
    if not f.exists():
        costs=[r for t in TASKS for r in read(f.parent/(t+'.json')).values()]
        publish(f,dict(predictions=sha(mark(TRIAL,s)),table=table(f.with_suffix('.csv'),costs),
             seconds=monotonic()-tic,utc=utc()))
    m=read(f)
    assert sha(mark(TRIAL,s))==m['predictions']and sha(f.with_suffix('.csv'))==m['table']
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('job',choices=('cal','review','contrast','diagnose'))
    execute(p.parse_args().job)
