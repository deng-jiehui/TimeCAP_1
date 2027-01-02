"""Intervene separately on the pre-search order, receipt and adoption with original per-example decisions."""
from value_replyorder import (np,digest,sha,Path,publish,table,SEED,SEEDS,ArgumentParser,monotonic,
        read,utc,lru_cache,TASKS,CLOSE,PREP,PRIMARY,PRIOR,CLOUD,TRIAL,ARMS,PEER,EARLY,FEWER,EARLY_SAME,
        FORCE,ALWAYS,STOP_FREE,TRUST,ASSIGNMENTS,COMMON,TWO,FACTUAL,HIDDEN,BACKWARD,WORDS,RETRY,
        orders,TICKET,reservations,prior,STATS,LOG)
from value_replyprobe import measured,EXTRA,mark as source,names,responses,enabled
from value_incrementcontrol import (metadata,starting,sources,BENCH,AUTOREPORT,count,prediction,REDACT,
        ALWAYS as OVERRIDE,freeze,review_calibration,mark,result,pick,strict,evaluate)
from unittest.mock import patch
import value_boundaryfactor as factor,value_replyorder,value_replyprobe,value_trials,value_incrementcontrol

FOLDER=PREP/'results'
LATE='hour_delay'
HOLDBACK='peer_hour_delay'
MATCH='both_answered'
REFERENCE='peer_both_answered'
AFFIRM='force_answer'
BEFORE='allow_all_and_force'
ABOVE='append_autonomous'
BALANCED='append_peer'
COMBINE='append_all_peer'
REPLACE='automatic_chain'
STRESS=(LATE,HOLDBACK,MATCH,REFERENCE,REDACT,AFFIRM,BEFORE)
PRIMARY_GROUP=(FEWER,PEER,PRIMARY,PRIOR,EARLY_SAME,EARLY,REDACT,FORCE,ALWAYS,STOP_FREE,AFFIRM,BEFORE,LATE,
              RETRY,FACTUAL,RETRY+WORDS,BACKWARD+WORDS,HIDDEN+WORDS,CLOUD,BENCH,AUTOREPORT)


def effects():
    return [','.join((TRUST,*PRIMARY_GROUP)),','.join((PEER,PRIMARY,EARLY)),','.join((LATE,HOLDBACK)),
        ','.join((MATCH,REFERENCE)),','.join((ABOVE,BENCH,BALANCED,COMBINE,REPLACE)),
        ','.join((FACTUAL,RETRY)),','.join((RETRY+WORDS,RETRY)),','.join((COMMON+TRUST,COMMON+FACTUAL,
          COMMON+RETRY+WORDS))]


def config():
    return dict(code=sha(Path(__file__)),seeds=list(SEEDS),seed=SEED,orders=sha(TICKET),history=sha(LOG),
           experience=sha(STATS),input=[sha(source(CLOSE,k))for k in (0,EXTRA)],prior=metadata(CLOSE),
           benchmark=sources(CLOSE),main=TRUST,comparison=effects(),components=list(TWO),
           dependencies=[sha(Path(v.__file__))for v in (value_replyorder,value_replyprobe,value_trials,
                            value_incrementcontrol,factor)])


def answers(t,lag):
    z=prior(t,CLOSE)
    x,h=measured(t,CLOSE,lag)
    assert not x[~h].any()and np.isfinite(x).all()
    if enabled(t):
        r=responses(t,CLOSE,lag)
        assert x.shape[1]==len(names(t))==r['x'].shape[1]
        assert np.all(~h|np.isfinite(r['x']))
    return dict(x=x,seen=h,times=z['times'])


def observed(q,g):
    hit=np.zeros(len(q),bool)
    good=q>=0
    hit[good]=g['seen'][np.flatnonzero(good),q[good]]
    return hit


def compare(x,y):
    a=x['request'][0];b=y['request'][0]
    return dict(both=int(((a>=0)&(b>=0)).sum()),same=int(((a>=0)&(a==b)).sum()),
           shared_hits=int((x['observed'][0]&y['observed'][0]).sum()),
           different_prob=int((x['p']!=y['p']).any((0,2)).sum()),
           different_label=int((x['pred']!=y['pred']).any(0).sum()),
           added=int(((a>=0)&(b<0)).sum()),dropped=int(((a<0)&(b>=0)).sum()))


def dataflow(t,z,orders_,f):
    a=orders_[TRUST];b=orders_[FEWER];m=(a>=0)&(b>=0)
    common=observed(a,f)&observed(b,f)
    assert not np.any(common&~m)
    out=dict(orders_)
    out.update({LATE:a,HOLDBACK:b,MATCH:np.where(common,a,-1),REFERENCE:np.where(common,b,-1),
        REDACT:a,AFFIRM:a,BEFORE:orders_[FORCE]})
    return out


def forecast(t,s):
    assert s==CLOSE
    z=prior(t,s);arms=starting(t,s)
    raw,a=orders(t)
    g=answers(t,0);lagged=answers(t,EXTRA)
    q=dataflow(t,z,raw,g)
    rows=[]
    for k in (*ARMS,*STRESS):
        version={AFFIRM:OVERRIDE,BEFORE:OVERRIDE}.get(k,k)
        u=lagged if k in (LATE,HOLDBACK)else g
        ans,x=prediction(z,q[k],u,a,version)
        strict(z,ans)
        arms[k]=ans
        rows.append(count(t,z,k,ans,(None,None,x)))
    for k in (FEWER,EARLY_SAME,LATE,HOLDBACK,AFFIRM,REDACT):
        np.testing.assert_array_equal(arms[k]['asked'],arms[TRUST]['asked'])
    for k in (AFFIRM,REDACT):np.testing.assert_array_equal(arms[k]['observed'],arms[TRUST]['observed'])
    np.testing.assert_array_equal(arms[REDACT]['p'],z['p'])
    np.testing.assert_array_equal(arms[MATCH]['observed'],arms[REFERENCE]['observed'])
    # Can a *parallel* answer add anything to the banked two-step method? Neither schedule sees the other.
    for k,parent,key in [(ABOVE,BENCH,TRUST),(BALANCED,BENCH,FEWER),(COMBINE,BENCH,PEER),
                            (REPLACE,AUTOREPORT,PEER)]:
        before=z|dict(p=arms[parent]['p'],pred=arms[parent]['pred'])
        ans,x=prediction(before,q[key],g,a,k)
        strict(before,ans)
        arms[k]=ans
        rows.append(count(t,before,k,ans,(None,None,x)))
    checks=[dict(task=t,other=k,**compare(arms[TRUST],arms[k]))for k in ARMS if k!=TRUST]
    p=FOLDER/CLOSE/(t+'.json')
    m=dict(rows=rows,checks=checks)
    if p.exists():assert read(p)==m
    else:publish(p,m)
    return arms


def run():
    tic=monotonic();reservations()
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
