"""A field is a binding request only if the writer explicitly accepts it.

A separate chronological slice learns how much to trust each signed answer. Commit to
issuer, feature, exposure and whether to search before opening any current record.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,Path,sha,digest,read,publish,table,
    np,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from itertools import product
from value_validity import (PHASES,CLOSE,posterior,freeze,snapshot,pick,result,strict,
        review_calibration,MAXIMUM,PRIMARY,INCUMBENT,PRIOR,origin,softmax)
from value_regional import CURRENT,CAUTION,PHASE1,PHASE2,desk,cards,EURO
from value_regionalfit import future,MATERIAL,NUMBERS,EPS
from value_editor import THEME,PHRASE,INK,SELF,BLIND,NOISE,STYLES
from value_offerdesk import (AGENT,FAST,AUTO,SOURCE_MATCH,CALENDAR,QUESTION,PREVIOUS,
    RAW,REWRITTEN,NO_GATE,FORCE,FORCED,REPLAY,STALE,HIDE,STAMP_ONLY,lookup,best,match)
from value_attest import OUTPUT,ALIGN,CONTENT,KINDS,mark as assessed
from value_releaseunit import relevant,find,screen
from value_releaseaudit import TRIAL as PRECHECK
from value_ratify import offers,ratified,PROOF as INTENTS
from value_sizing import (SIZE,DIRECTIONS,POLICY,BOTH,NAIVE,ONE,SCHEMES,shrink,repay,quadratic,trained,
    price,tariff,stamp as bills)
import value_ratify,value_sizing,value_releaseunit,value_offerdesk,value_trials,value_regionalfit

TRIAL='redeem'
HOME=OUTPUT/'redeem'
MAIN='confirmed'
CERTIFIED='compressed'
STRICT='literal'
SENSE='screened'
LOOSE='unconfirmed'
CONTENT_ONLY='screen_auto'
SLOT='same_intent'


def adjust(z,a,h,seen,delta,full=False,zero=False):
    ix=np.arange(len(a));k=h['k']
    factor=h['fraction'][a,(delta>0).astype(int)]
    if full:factor=np.ones_like(factor)
    if zero:factor=np.zeros_like(factor)
    factor=np.where(seen&(a>=0)&(delta!=0.),factor,0.)
    assert (factor>=0.).all() and (factor<=1.).all() and np.all(abs(delta)<=MAXIMUM)
    p=z['p']
    assert p.min()>=1.e-20
    d=np.zeros((len(a),k));d[ix,a%k]=delta
    # Identical floor, operation and axes to the historical forward replay.
    q=softmax(np.log(p)+d[None],axis=-1)
    new=p+factor[None,:,None]*(q-p)
    new[:,factor==0]=p[:,factor==0]
    return new


def change(z,a,h,d,full=False,zero=False):
    ix=np.arange(len(a));j=a//h['k'];c=a%h['k']
    seen=(a>=0)&d['seen'][ix,j]
    delta=np.where(seen&d['ok'][ix,j],d['shift'][ix,j,c],0.)
    p=adjust(z,a,h,seen,delta,full,zero)
    def rep(v):return np.broadcast_to(v,z['pred'].shape).copy()
    out=dict(request=rep(a),observed=rep(seen),asked=rep(a>=0),p=p,pred=posterior(z,p),
            step=np.max(abs(p-z['p']),axis=2))
    strict(z,out)
    return out


def shorten(z,a,h):
    # For one changed class logit, posterior coordinates lie on a line segment between the
    # unchanged distribution and the respective maximal signed exposure. Argmax regions for
    # the fixed affine decoder are convex, including deterministic tie-breaking.
    possible=np.zeros(len(a),bool)
    for sign in DIRECTIONS:
        p=adjust(z,a,h,a>=0,np.full(len(a),sign*MAXIMUM))
        possible|=np.any(posterior(z,p)!=z['pred'],axis=0)
    return np.where(possible,a,-1)


def schedule(t,z,plans,later):
    h=plans[POLICY];pay=h['active'];book=offers(t)
    agent,role=best(pay,book)
    actual=agent>=0
    auto=best(pay)[0]
    any_=best(h['forced'],book,True)[0]
    source=h['offer'];useful=screen(t,h)
    actions={
        MAIN:agent,CERTIFIED:shorten(z,agent,h),FAST:auto,AUTO:best(h['pooled'])[0],
        CALENDAR:np.where(actual,auto,-1),
        SOURCE_MATCH:np.where(actual,best(pay*(source[None]==source[agent,None]))[0],-1),
        LOOSE:best(pay,lookup(t))[0],STRICT:best(pay,find(t))[0],
        SENSE:best(pay*useful,book)[0],CONTENT_ONLY:best(pay*useful)[0],
        QUESTION:best(pay,lookup(t,what=QUESTION))[0],
        PREVIOUS:best(pay,offers(t,phase=PHASE1))[0],
        REPLAY:best(later['active'],book)[0],
        NO_GATE:agent,FORCE:any_,FORCED:any_,HIDE:agent,STAMP_ONLY:agent}
    for mode in (BOTH,NAIVE,ONE):
        actions[mode]=best(plans[mode]['active'],book)[0]
    for style in (BLIND,NOISE):
        actions[style]=best(pay,offers(t,style=style))[0]
    for query in INK:
        actions[query]=best(pay,offers(t,word=query))[0]
        for style in STYLES:
            actions['_'.join((SLOT,style,query))]=match(role,offers(t,style=style,word=query).ravel())
    assert (actual==(actions[CALENDAR]>=0)).all()and(actual==(actions[SOURCE_MATCH]>=0)).all()
    assert (source[agent[actual]]==source[actions[SOURCE_MATCH][actual]]).all()
    return actions,role


def spec(s):
    return dict(code=sha(Path(__file__)),stage=s,rates=[sha(bills(a))for a in (CURRENT,CAUTION)],
        accept=sha(INTENTS),eligibility=[sha(assessed(a))for a in KINDS],previous=sha(snapshot(PRECHECK,s)),
        codebase=[sha(Path(m.__file__))for m in (value_ratify,value_sizing,value_releaseunit,
                 value_offerdesk,value_trials,value_regionalfit)],seed=SEED,seeds=list(SEEDS))


def suite(t,s):
    z=origin(t,s,PRIMARY)
    plans={v:tariff(t,z,CURRENT,v)for v in SCHEMES}
    later=tariff(t,z,CAUTION,POLICY)
    actions,role=schedule(t,z,plans,later)
    intent=HOME/s/(t+'.json')
    record=dict(spec=spec(s),orders={k:v.tolist()for k,v in actions.items()},role=role.tolist())
    if intent.exists():assert read(intent)==record
    else:publish(intent,record)
    old=result(PRECHECK,t,s)
    out={v:pick(old,v)for v in (PRIOR,PRIMARY,'strict_agent',AGENT,'verified')}
    receipt=future(t,s,CURRENT,MATERIAL,z)
    metadata=future(t,s,CURRENT,NUMBERS,z)
    delay=future(t,s,CAUTION,MATERIAL,z)
    for name,a in actions.items():
        price_=later if name==REPLAY else plans.get(name,plans[POLICY])
        source=delay if name==REPLAY else metadata if name==HIDE else receipt
        out[name]=change(z,a,price_,source,name in (FORCED,NO_GATE),name==STAMP_ONLY)
    np.testing.assert_array_equal(out[CERTIFIED]['pred'],out[MAIN]['pred'])
    for name in (FAST,AUTO,CALENDAR,SOURCE_MATCH,STRICT,LOOSE,SENSE,CONTENT_ONLY,
                 PREVIOUS,RAW,REWRITTEN,BLIND,NOISE):
        equal=actions[MAIN]==actions[name]
        np.testing.assert_array_equal(out[MAIN]['p'][:,equal],out[name]['p'][:,equal])
    return out


def run(s):
    freeze(TRIAL,s,spec(s),suite,False)
    flag=HOME/s/'complete.json'
    signatures={t:sha(flag.parent/(t+'.json'))for t in TASKS}
    note=dict(spec=spec(s),intents=signatures,forecasts=sha(snapshot(TRIAL,s)))
    if flag.exists():assert read(flag)==note
    else:publish(flag,note)
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES);run(p.parse_args().stage)
