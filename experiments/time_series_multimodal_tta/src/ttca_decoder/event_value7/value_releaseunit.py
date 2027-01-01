"""Learn whether a search is justified using units of independent publication.

A score for the third reply from the same edition still belongs to that edition. The full sample
including repeated decisions stays in the final paired comparison. No current ID is used before querying.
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

UNITARY='edition'
REPEAT='decision'
VERSIONS=(UNITARY,REPEAT)
PHYSICAL='contract'
ANY='loose'
REAL='actual'
TRUST='credit'
PENALTIES=(PHYSICAL,ANY)
BOUND=MAXIMUM


def share(keys,on):
    # For any eligible field, one complete unit of weight per UNIQUE observed release, even if only
    # some of its appearances are usable in the forward training history.
    if keys.ndim!=1 or on.ndim!=2:raise ValueError('Expected one issuer and a binary fields matrix')
    if np.any(on[keys=='']):raise ValueError('Missing release identity')
    _,index=np.unique(keys,return_inverse=True)
    count=np.zeros((int(index.max())+1,on.shape[1]),int)
    np.add.at(count,index,on.astype(int))
    return np.where(on,1./np.maximum(1.,count[index]),0.)


@lru_cache(42)
def replicate(t,rule,version):
    h=history_(t,rule);d,book=desk(t,rule)
    ix=permitted(t)
    receipt=d['receipt'][h['ix'][ix]]
    ok=h['active'][ix]
    factor=np.zeros(ok.shape,float)
    for j in range(len(book)):
        cols=d['offer']==j
        factor[:,cols]=share(receipt[:,j],ok[:,cols])if version==UNITARY else ok[:,cols].astype(float)
    assert np.all((factor>0)==ok)
    return factor


def utility(g,f,wt,w):
    # The within-issue mean of squares is at least the square of the within-issue mean.
    benefit=w@(wt*g);net=w@(wt*f)
    width=np.sqrt(w@(wt*g*g)+EQUALIZATION)
    safer=net/np.sqrt(w@(wt*f*f)+1.)
    gross=benefit/(1.+width)
    valid=(wt.sum(0)>=ENOUGH-EPS)[None]
    funded=(benefit>0.)&(net>=-EPS)&valid
    return np.where(funded,gross*(1.+safer),0.),np.where(valid,gross,-np.inf)


def commitments(h,wt,w):
    g,f,d=h
    approvals=[]
    for sign in (-1.,1.):
        a=wt*(d*sign>EPS)
        mass=a.sum(0)[None]
        benefit=w@(a*g)
        correct=w@(a*f)
        approvals.append((mass>=ENOUGH-EPS)&(benefit>EPS)&(correct>=-EPS))
    return np.stack(approvals,-1)


def reachable(z,c,sign):
    p=z['p'];delta=np.zeros_like(p)
    delta[...,c]=sign*BOUND
    alt=posterior(z,moved(p,delta))
    return np.any(alt!=z['pred'],axis=0)


def forecast_price(t,s,rule,version):
    z=origin(t,s,PRIMARY)
    baseline=score(t,z,rule)
    k=baseline['k']
    g,f,d=baseline['local'];w=baseline['w']
    wt=np.repeat(replicate(t,rule,version),k,axis=1)
    assert not np.any((d!=0)&(wt==0))
    fixed,a=utility(g,f,wt,np.ones_like(w))
    adaptive,b=utility(g,f,wt,w)
    if version==REPEAT:
        np.testing.assert_allclose(fixed,baseline['fixed'],atol=1.e-9)
        np.testing.assert_allclose(np.sqrt(fixed*adaptive),baseline['active'],atol=1.e-9)
    allowed_=commitments((g,f,d),wt,w)
    possible=np.stack([np.stack([reachable(z,c,sign)for sign in (-1.,1.)],-1)for c in range(k)],axis=1)
    return baseline|dict(earned=np.sqrt(fixed*adaptive),total=fixed,unconditional=.5*(a+b),
              mass=wt.sum(0),approved=allowed_,possible=possible)


@lru_cache(24)
def relevant(t):
    if t not in informative():return np.full(len(cards(t)),-1)
    review=ratings(CONTENT)[t]
    return np.array([review[str(j)][0]for j in range(len(cards(t)))])


def compliant(t,proposal,mode=PHYSICAL):
    if proposal['index']<0:return -1
    if mode==ANY:return proposal['index']
    record=ratings(ALIGN)[t]
    for j in proposal['matched']:
        ok,_,_=record[identity(j,proposal['text'])]
        if ok==0:return int(j)
    return -1


@lru_cache(512)
def find(t,phase=PHASE2,style=SELF,kind='both',mode=PHYSICAL):
    k=len(SPEC[t]['classes'])
    a=routes(phase)
    types=INK if kind=='both'else (kind,)
    result_=[]
    for c,role in questions(t):
        pair=a['entries'][t][ref(c,role)][style]
        idx=[]
        for part in types:
            j=compliant(t,pair[part],mode)
            idx.append(j*k+c if j>=0 else -1)
        result_.append(idx)
    return np.array(result_,int).reshape(-1,len(types))


def screen(t,offer,useful=True):
    effect=np.repeat(relevant(t)==0,offer['k'])if useful else np.ones(offer['active'].shape[1],bool)
    return effect[None]


def apply(t,z,a,stats,seen,gate=True,hide=False):
    n=len(a);k=stats['k'];ix=np.arange(n)
    j,c=a//k,a%k
    asked=a>=0
    observed=asked&seen['seen'][ix,j]
    ok=observed&seen['ok'][ix,j]
    step=seen['shift'][ix,j,c]
    if gate:ok&=stats['approved'][ix,a,(step>0).astype(int)]
    if hide:ok[:]=False
    update=np.zeros((n,k));update[ix,c]=np.where(ok,step,0.)
    return delivery(z,a,asked,observed,update)


def certify(a,h):
    """If a sole class log-odds change cannot alter a decision in either approved direction, skip."""
    i=np.arange(len(a))
    retain=h['approved'][i,a]&h['possible'][i,a%h['k']]
    return np.where(retain.any(1),a,-1)


def audit():
    # Training prices only. In particular no calibration gains or coverage enter this exercise.
    for t in TASKS:
        if t not in informative():continue
        m=desk(t)[0];ix=permitted(t);g=history_(t)
        for v in VERSIONS:
            wt=replicate(t,CURRENT,v)
            print(t,v,len(ix),round(wt.sum(),2),int((wt.sum(0)>=ENOUGH-EPS).sum()),flush=True)
        for group in (0,1):
            idx=period(t)[group+1]
            assert np.all(g['last'][idx]<g['cut'][idx])
        for s in (CLOSE,):
            a=forecast_price(t,s,CURRENT,REPEAT)
            b=forecast_price(t,s,CURRENT,UNITARY)
            assert np.all(b['mass']<=a['mass']+EPS)


if __name__=='__main__':
    p=ArgumentParser();p.parse_args();audit()
