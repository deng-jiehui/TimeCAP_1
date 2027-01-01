"""Learn separate spending fractions for positive and negative replies on distinct releases.

For a fixed prior p, likelihood update q, truth e and exposure u, Brier gain is exactly
u * G + u * (1-u) * ||q-p||^2 / 2, where G is the gain from fully trusting the update.
This identity allows exact scoring of a partial update from a stored forward transcript.
"""
from value_data import (OUT,CACHE,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,
    np,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from datetime import datetime,timezone
from hashlib import sha1,sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import csv,gzip,lzma,json,os,re,time,requests
from value_wireclock import PLAN,scope
from value_validity import BASE,TRAIN,CLOSE,PHASES,prior,informative,state,STAMP
from value_validity import (history,controls,posterior,normal,residual,freeze,snapshot,pick,result,strict,
        review_calibration,absent,delivery,moved,UNIT,MAXIMUM,EPSILON,infer,evaluate,PRIMARY,INCUMBENT,
        PRIOR,origin,STUDY,AUTOMATIC,softmax,logit,expit,product,chain)
from value_purchases import weights,value,ENOUGH
from value_skills import logits
from value_data import training,fixed
import value_wireclock,value_validity,value_trials,value_assimilate,value_actionloss,value_purchases
from value_euroclose import (WHERE,VAULT,SIGN,LIST,SOURCE,H,DELAY,LATER,HISTORY,raw,positions)
from value_facets import collection,NOTE,POINT,AERO,PAPER
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_voices import words,token_score
from value_antecedent import project
import value_facets,value_euroclose,value_seek,value_recipe,value_voices
from value_regional import (HOME,RULES,CURRENT,CAUTION,EURO,DAYS,MIN,COLUMNS,EFFECTS,PHASE1,
    PHASE2,ASSIGN,CHUNK,period,before,desk,cards,mark as archives)
import value_regional
from scipy.special import ndtri
from value_regionalfit import (load as history_,mark as mature,training_data,forward,future,
        MATERIAL,NUMBERS,ERASE,EPS,readout)
from value_leadjudge import (Model,hardware,ExitStack,MODEL_CACHE)
import value_regionalfit,value_leadjudge
from value_jurors import verdict,shortlist,LABELS,heading,MARK as COVERAGE
from value_index import storage,vi,query as vectorize,signature,META
import value_jurors,value_index
from value_editor import (BRAIN,THEME,PHRASE,INK,SELF,BLIND,NOISE,STYLES,SUPPORT,RIVAL,SLOTS,
    BANK,questions,ref,importance,menu,cite,dest as manuscripts,answers)
import value_editor
from value_regionindex import routes,located,report,plain
import value_regionindex
from value_offerdesk import (PLACE,AGENT,FAST,AUTO,SOURCE_MATCH,CALENDAR,PERMITTED,POLICIES,
       QUESTION,PRIORITY,SOFT,WITHOUT,PREVIOUS,RAW,REWRITTEN,NO_GATE,FORCE,FORCED,REPLAY,STALE,HIDE,
       STAMP_ONLY,permitted,soft,score,candidates,lookup,best,match,all_plans,execute)
import value_offerdesk
from value_jurors import ORDER
from value_editor import context
import value_fieldtrace
from value_attest import (OUTPUT,ALIGN,CONTENT,KINDS,ROTATION,STATES,description,
         identity,mark as assessed,grade,ratings)
import value_attest
from value_purchases import EQUALIZATION
from value_releaseunit import (UNITARY,REPEAT,VERSIONS,PHYSICAL,ANY,REAL,TRUST,BOUND,share,
    replicate,utility,commitments,reachable,forecast_price,relevant,compliant,find,screen,apply,certify)
import value_releaseunit
from value_releaseaudit import TRIAL as PRECHECK
import value_releaseaudit
from value_ratify import offers,ratified,PROOF as INTENTS
import value_ratify

SIZE=OUTPUT/'amounts'
DIRECTIONS=(-1,1)
POLICY='precommitted'
BOTH='symmetric'
NAIVE='full'
ONE='appearance'
SCHEMES=(POLICY,BOTH,NAIVE,ONE)


def shrink(g,cost,factor):
    mass=factor.sum(0)
    linear=(factor*(g+cost)).sum(0)
    quadratic=(factor*cost).sum(0)
    f=np.divide(linear,2.*quadratic,out=np.zeros_like(linear),where=(quadratic>EPS)&(mass>=ENOUGH-EPS))
    return f.clip(0.,1.)


def repay(g,cost,alpha):
    return alpha*g+alpha*(1.-alpha)*cost


def quadratic(z,shift):
    # Use the same posterior as the base reader including its numerical probability floor.
    n,m,k=shift.shape;cost=np.zeros_like(shift)
    for l in range(len(z['p'])):
        p=z['p'][l,:,None,:]
        for c in range(k):
            d=np.zeros_like(shift);d[:,:,c]=shift[:,:,c]
            q=softmax(np.log(p.clip(min=1.e-20))+d,axis=-1)
            cost[:,:,c]+=.5*((q-p)**2).sum(2)/len(z['p'])
    cost[shift==0.]=0.
    return cost


def weights_(t,rule,version,ix):
    if version==ONE:return history_(t,rule)['active'][ix].astype(float)
    d,meta=desk(t,rule)
    h=history_(t,rule)
    receipt=d['receipt'][h['ix'][ix]]
    ok=h['active'][ix]
    out=np.zeros_like(ok,float)
    for j in range(len(meta)):
        cols=d['offer']==j
        out[:,cols]=share(receipt[:,j],ok[:,cols])
    return out


def prepare(t,rule):
    h=history_(t,rule)
    initial,learning,priced=period(t)
    trained=np.intersect1d(learning,before(t,PHASE2))
    assert not np.any(np.isin(trained,priced))
    assert h['end'][trained].max()<h['cut'][priced].min()
    d=h['delta'];n,m,k=d.shape
    payment=quadratic(prior(t),d).reshape(n,-1)
    gain=h['brier'].reshape(n,-1)
    direction=d.reshape(n,-1)
    portions={};out=dict(training=trained,pricing=priced,ix=h['ix'],cost=payment)
    for mode in SCHEMES:
        if mode!=ONE and portions:
            coef=portions[POLICY]
        else:
            coef=np.repeat(weights_(t,rule,mode,trained),k,axis=1)
        portions[mode]=coef
        independent=np.repeat(weights_(t,rule,mode,priced),k,axis=1)
        fraction=[]
        for sign in DIRECTIONS:
            w=coef if mode==BOTH else coef*(direction[trained]*sign>EPS)
            f=np.ones(m*k)if mode==NAIVE else shrink(gain[trained],payment[trained],w)
            fraction.append(f)
        frac=np.stack(fraction,axis=-1)
        alpha=np.where(direction[priced]>0,frac[None,:,1],frac[None,:,0])
        delta=repay(gain[priced],payment[priced],alpha)
        out.update({mode+'_price':delta,mode+'_size':frac,mode+'_exposure':independent})
    return out


def config(rule):
    return dict(code=sha(Path(__file__)),base=sha(mature(rule)),reader=sha(Path(value_regionalfit.__file__)),
       fees=sha(Path(value_releaseunit.__file__)),rule=rule,variants=list(SCHEMES),minimum=ENOUGH,
       seed=SEED,seeds=list(SEEDS),eps=EPS)


def stamp(rule):return SIZE/rule/'complete.json'


def build(rule):
    d=stamp(rule);tic=monotonic();cfg=config(rule)
    if d.exists():
        assert read(d)['spec']==cfg
        return
    files={};rows=[]
    for t in TASKS:
        sig=d.parent/(t+'.json');f=sig.with_suffix('.npz')
        if not sig.exists():
            items=prepare(t,rule)
            if f.exists():
                with np.load(f,allow_pickle=False)as old:
                    for a,b in items.items():np.testing.assert_array_equal(old[a],b)
            else:save_npz(f,**items)
            table_=[]
            for mode in SCHEMES:
                r=items[mode+'_size']
                dollars=(items[mode+'_price']*items[mode+'_exposure']).sum(0)
                table_.append(dict(task=t,training=len(items['training']),pricing=len(items['pricing']),
                    method=mode,partial=int(((r>EPS)&(r<1.-EPS)).sum()),unchanged=int((r<=EPS).sum()),
                    active=int((r>EPS).sum()),profitable=int((dollars>EPS).sum())))
            publish(sig,dict(spec=cfg,rows=table_,file=sha(f)))
        a=read(sig)
        assert a['spec']==cfg and sha(f)==a['file']
        files[t]=sha(sig);rows.extend(a['rows'])
        print(utc(),rule,t,rows[-4]['active'],rows[-4]['profitable'],round(monotonic()-tic,2),flush=True)
    publish(d,dict(spec=cfg,files=files,summary=table(d.with_suffix('.csv'),rows),
                   seconds=monotonic()-tic,utc=utc()))


@lru_cache(14)
def trained(t,rule):
    d=stamp(rule);sig=d.parent/(t+'.json');f=sig.with_suffix('.npz')
    assert read(d)['spec']==config(rule)and read(d)['files'][t]==sha(sig)
    assert read(sig)['file']==sha(f)
    with np.load(f,allow_pickle=False)as src:return dict(src)


def price(g,w,importance_):
    benefit=w@(importance_*g)
    variance=w@(importance_*g*g)
    mass=importance_.sum(axis=0)
    valid=mass>=ENOUGH-EPS
    return np.where(valid[None],benefit/(1.+np.sqrt(variance+EQUALIZATION)),-np.inf)


def tariff(t,z,rule,mode):
    d=trained(t,rule);h=history_(t,rule)
    use=d['pricing'];k=h['p'].shape[1];p=h['p'][use]
    w=weights(z['p'].mean(0),p)
    earnings=d[mode+'_price'];wt=d[mode+'_exposure']
    local=price(earnings,w,wt)
    overall=price(earnings,np.ones_like(w),wt)
    safe=np.sqrt(local.clip(min=0)*overall.clip(min=0))
    return dict(active=safe,pooled=overall,forced=(overall+local)*.5,fraction=d[mode+'_size'],
           offer=np.repeat(desk(t,rule)[0]['offer'],k),k=k)


def move(z,a,plan,observation,full=False,zero=False):
    n=len(a);ix=np.arange(n);k=plan['k'];j,c=a//k,a%k
    seen=(a>=0)&observation['seen'][ix,j]
    valid=seen&observation['ok'][ix,j]
    delta=observation['shift'][ix,j,c]
    shift=np.zeros((n,k))
    shift[ix,c]=np.where(valid,delta,0.)
    alpha=plan['fraction'][a,(delta>0).astype(int)]
    if full:alpha=np.ones_like(alpha)
    if zero:alpha=np.zeros_like(alpha)
    return mix(z,a,seen,shift,alpha)


def mix(z,a,seen,shift,alpha):
    base=z['p'];target=moved(base,shift)
    assert np.all((alpha>=0.)&(alpha<=1.))
    p=base+alpha[None,:,None]*(target-base)
    keep=(alpha<=0.)|np.all(shift==0.,axis=1)
    p[:,keep]=base[:,keep]
    def rep(v):return np.broadcast_to(v,z['pred'].shape).copy()
    r=dict(p=p,pred=posterior(z,p),request=rep(a),asked=rep(a>=0),observed=rep(seen),
           step=np.max(abs(p-base),axis=2))
    strict(z,r)
    return r


if __name__=='__main__':
    p=ArgumentParser();p.parse_args()
    for r in RULES:build(r)
