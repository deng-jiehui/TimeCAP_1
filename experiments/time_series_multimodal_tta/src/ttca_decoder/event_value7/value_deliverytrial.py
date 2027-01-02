"""On the original open requests, append genuinely new reports. No extra calls on already-paid days."""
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

from value_localmenu import CURRENT,FIXED,RECOVER,NO_NAME,forecast
from value_supplements import registered,source,added,extra,PROVIDERS,DEST,REGISTER
from value_localread import common,pack,collect
from value_unanchored import HIDE,CARRY,product
from value_redelivery import MATCHES,pairs as authorizations,resolve
from unittest.mock import patch
from value_family import pairs
import value_supplements,value_redelivery,value_unanchored,value_localread

PARENT=TRIAL
ADDED='newdelivery'
OFFER='additional'
ANY='open_extra'
FULL='full_automatic'
MEAN='full_mean'
FIXED_DAY='full_same_day'
BEFORE='pre_expansion'
SCHEDULE='scheduled'
LIMITED='same_extra'
CONSERVE='force_purchase'
DENY='hide_answers'
WITHOUT='without_gate'
UNASKED='no_priority'
PROBES=(OFFER,ANY,FULL,MEAN,LIMITED,CONSERVE)
LAST=(BEFORE,OPEN,TOTAL,PRIMARY,PRIOR,RECOVER+BOTH)
OUTPUT=DEST/'admission'
REFERENCE={OFFER:BEFORE,ANY:BEFORE,FULL:OPEN,MEAN:TOTAL,CONSERVE:BEFORE,
           LIMITED:BEFORE,DENY:BEFORE,WITHOUT:BEFORE}
EXPERIMENT=tuple(REFERENCE)+(FIXED_DAY,)


def family():
    return [','.join([OFFER,BEFORE,PRIMARY,PRIOR,OPEN,TOTAL,FULL,MEAN,LIMITED,FIXED_DAY,ANY,DENY,WITHOUT,CONSERVE]),
        FULL+','+OPEN,MEAN+','+TOTAL,ANY+','+BEFORE]


def bid(t,z,terms,old,slots,prices,old_prices):
    n=len(z['times']);m=len(terms)
    if not m:
        return dict(authorized=np.zeros(n,int),ids=z['ids'])|{k:np.full(n,-1,int)for k in PROBES}
    b,a=forecast(z)
    can=np.zeros((n,m),bool)
    for r in slots:
        if r['identity']==HIDE and r['arm']==BOTH:
            can[:,r['j']]|=(a==r['a'])&(b==r['b'])
    available=old[FIXED]<0
    can&=available[:,None]
    p=prices[TWO];every=np.ones_like(can)
    q={OFFER:choose(p,can),ANY:choose(p,every&available[:,None]),
       CONSERVE:choose(p,can,prices[FORCE])}
    q[LIMITED]=choose(p,every&(q[OFFER]>=0)[:,None])
    for name,mode,ref in ((FULL,TWO,OPEN),(MEAN,UNIFORM,TOTAL)):
        prior_bid=old_prices[mode]
        np.testing.assert_equal(choose(prior_bid,np.ones_like(prior_bid,bool)),old[ref])
        q[name]=choose(prices[mode],prices[mode]>prior_bid.max(1,keepdims=True))
    np.testing.assert_equal(q[LIMITED]>=0,q[OFFER]>=0)
    assert np.all((q[OFFER]<0)|available)
    return q|dict(ids=z['ids'],authorized=can.sum(1))


def stock(t,z,d):
    terms=added(t)
    if not terms:return bid(t,z,terms,d,[],{},{})
    with registered():
        return bid(t,z,terms,d,authorizations(t),pricing(t,z,terms),pricing(t,z,menu()[t]['terms']))


def cfg(stage):
    return dict(code=sha(Path(__file__)),stage=stage,seed=SEED,seeds=list(SEEDS),parent=sha(mark(PARENT,stage)),
       orders=sha(note(stage)),offers=sha(REGISTER),questions=sha(MATCHES),arms=list(EXPERIMENT),
       contrasts=family(),gate=ENOUGH,documents=sha(DUE),
       modules=[sha(Path(m.__file__))for m in (value_redelivery,value_supplements,value_unanchored,
           value_localpay,value_localmenu,value_localread,value_countertest,value_trials)])


def reservations(stage):return OUTPUT/stage/'sealed.json'


def reserve(stage):
    now=monotonic();f=reservations(stage)
    resolve();p=cfg(stage)
    if f.exists():
        assert read(f)['cfg']==p
        return
    files={}
    for t in TASKS:
        a=f.parent/(t+'_orders.npz')
        if not a.exists():
            write_file(a,stock(t,prior(t,stage),orders(t,stage)))
        files[t]=sha(a)
    publish(f,dict(cfg=p,files=files,utc=utc(),seconds=monotonic()-now))


def replace(z,d,e,active):
    out={}
    for k in d:
        a=active[None,:,None]if k=='p'else active[None]
        out[k]=np.where(a,e[k],d[k])
    strict(z,out)
    return out


def dispatch(t,z,qs):
    with registered(),patch.object(value_localread,'ASSIGNED',PROBES):
        g=collect(t,z,qs,added(t))
    pieces={}
    for k in REFERENCE:
        order=k if k in PROBES else OFFER
        u=UNIFORM if k==MEAN else TWO
        h=common(g,u)
        option=ALWAYS if k==WITHOUT else REDACT if k==DENY else BOTH
        pieces[k]=probe(z,qs[order],h,h['a'],TOP,option)
    return pieces


def suite(t,s):
    z=prior(t,s);f=reservations(s)
    p=f.parent/(t+'_orders.npz')
    assert sha(p)==read(f)['files'][t]
    with np.load(p,allow_pickle=False)as raw:qs=dict(raw)
    np.testing.assert_equal(qs['ids'],z['ids'])
    o=result(PARENT,t,s)
    np.testing.assert_equal(o['ids'],z['ids'])
    scores={k:pick(o,FIXED if k==BEFORE else k)for k in LAST}
    groups=dispatch(t,z,qs);rows=[];offset=len(menu()[t]['terms'])
    for k,ref in REFERENCE.items():
        d,m,h=groups[k]
        d=d|dict(request=np.where(d['request']>=0,d['request']+offset,-1))
        use=h['q']>=0
        if ref==BEFORE:assert not np.any(use&scores[ref]['asked'].any(0))
        scores[k]=replace(z,scores[ref],d,use)
        rows.append(dict(t=t,arm=k,possible=int((qs['authorized']>0).sum()),**m))
    auto=scores[FULL];calendar=scores[OFFER]['asked'].any(0)
    assert np.all(~calendar|auto['asked'].all(0))
    scores[FIXED_DAY]=replace(z,absent(z),auto,calendar)
    for k in ('p','pred'):
        np.testing.assert_equal(scores[BEFORE][k],scores[DENY][k])
    for k in (FIXED_DAY,LIMITED,DENY,WITHOUT):
        np.testing.assert_equal(scores[OFFER]['asked'],scores[k]['asked'])
    report=f.parent/(t+'_orders.json')
    if not report.exists():publish(report,dict(rows=rows,source=sha(f)))
    assert read(report)==dict(rows=rows,source=sha(f))
    return scores


def run(s):
    if s=='compare':evaluate(ADDED,'receipt',family());return
    tic=monotonic();reserve(s);r=reservations(s)
    p=cfg(s)|dict(book=sha(r))
    freeze(ADDED,s,p,suite,False)
    f=r.parent/'complete.json'
    if not f.exists():
        rows=[]
        for t in TASKS:rows.extend(read(r.parent/(t+'_orders.json'))['rows'])
        publish(f,dict(cfg=p,source=sha(mark(ADDED,s)),table=table(f.with_suffix('.csv'),rows),
                       seconds=monotonic()-tic,utc=utc()))
    a=read(f)
    assert a['cfg']==p and a['source']==sha(mark(ADDED,s))and a['table']==sha(f.with_suffix('.csv'))
    if s==CLOSE:review_calibration(ADDED)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=(CLOSE,'review','compare'))
    run(p.parse_args().stage)
