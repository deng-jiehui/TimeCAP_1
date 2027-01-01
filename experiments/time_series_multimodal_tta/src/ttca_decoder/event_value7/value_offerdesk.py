"""Before retrieval, choose a hypothesis and a field, or decline. After retrieval, verify its direction.

Every variant uses the same fitted conditional odds reader. Re-running a proposal with another
wording or topic can never change the prediction when class and returned field are identical.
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

PLACE=HOME/'orders'
AGENT='evolved'
FAST='conditional'
AUTO='pooled'
SOURCE_MATCH='same_source'
CALENDAR='same_days'
PERMITTED='scope_auto'
POLICIES='scope_actor'
QUESTION='question'
PRIORITY='soft_auto'
SOFT='soft_actor'
WITHOUT='older_only'
PREVIOUS='first'
RAW='topic'
REWRITTEN='phrase'
NO_GATE='no_refusal'
FORCE='no_stop'
FORCED='neither'
REPLAY='delayed'
STALE='delayed_fixed'
HIDE='metadata'
EQUAL='same_decision'
STAMP_ONLY='zero'
REPRICED='unconstrained'
COUNT=2


def permitted(t):
    h=history_(t);d,_=desk(t);idx=period(t)[2]
    assert np.all(h['use'][idx])or t not in informative()
    return idx


def soft(t):
    d,_=desk(t)
    if t not in informative():return np.zeros(len(d['offer']))
    votes=read(COVERAGE)
    responses=votes['values']
    prior=[]
    for a,b in votes['index'][t]:
        left=1.-responses[a][-1]
        right=1.-responses[b][0]
        prior.append(np.sqrt(max(left,0.)*max(right,0.)))
    return np.array(prior)[d['offer']]


def score(t,z,rule):
    memo=history_(t,rule)
    ix=permitted(t)
    mu=memo['p'][ix]
    w=weights(z['p'].mean(0),mu)
    gain=memo['brier'][ix];net=memo['net'][ix]
    n,m,k=gain.shape
    valid=np.repeat(memo['active'][ix,:,None],k,axis=2)
    inputs=(gain.reshape(n,-1),net.reshape(n,-1),valid.reshape(n,-1))
    a,b=value(*inputs,w)
    fixed,g=value(*inputs,np.ones_like(w))
    plan=np.sqrt(a*fixed)
    raw=.5*(b+g)
    supported=inputs[-1].sum(0)>=ENOUGH
    raw=np.where(supported[None,:],raw,-np.inf)
    return dict(active=plan,fixed=fixed,any=raw,w=w,k=k,scope=np.repeat(shortlist(t),k),
        softness=np.repeat(soft(t),k),origin=np.repeat(desk(t,rule)[0]['offer'],k),
        local=(gain.reshape(n,-1),net.reshape(n,-1),memo['delta'][ix].reshape(n,-1)))


def candidates(t,phase,what,kind):
    spec=routes(phase)
    nclass=len(SPEC[t]['classes'])
    out=[]
    for c,role in questions(t):
        if what==QUESTION:
            x=spec['plain'][t][c]
        else:x=spec['entries'][t][ref(c,role)][what][kind]
        out.append(-1 if x['index']<0 else x['index']*nclass+c)
    return np.asarray(out,dtype=int)


def lookup(t,phase=PHASE2,what=SELF,word='both'):
    styles=INK if word=='both' else (word,)
    return np.column_stack([candidates(t,phase,what,version)for version in styles])


def best(scores,offer=None,force=False):
    n=len(scores)
    if offer is None:
        a=scores
    elif not offer.size:
        return np.full(n,-1,int),np.full(n,-1,int)
    else:
        ix=offer.reshape(-1)
        a=np.where((ix>=0)[None],scores[:,ix],-np.inf)
    j=a.argmax(axis=1)
    v=a[np.arange(n),j]
    keep=np.isfinite(v)&((v>EPS)|force)
    selected=j if offer is None else ix[j]
    role=np.full(n,-1,int) if offer is None else j//offer.shape[1]
    return np.where(keep,selected,-1),np.where(keep,role,-1)


def match(rows,keys):
    return np.where(rows>=0,keys[rows],-1) if len(keys) else np.full(len(rows),-1,int)


def all_plans(t,h):
    a=h['active'];n,m=a.shape
    proposals=lookup(t)
    active,role=best(a,proposals)
    open_,_=best(h['any'],proposals,True)
    chosen=active>=0
    main=best(a)[0]
    scope=a*h['scope'][None]
    soft_=a*h['softness'][None]
    use=h['origin']
    # All arms may decline and all share the same posterior predictor. A supported autonomous
    # action is always in the candidate set of the matched statistical control.
    table={AGENT:active,FAST:main,AUTO:best(h['fixed'])[0],
       CALENDAR:np.where(chosen,main,-1),
       SOURCE_MATCH:np.where(chosen,best(a*(use[None]==use[active,None]))[0],-1),
       PRIORITY:best(soft_)[0],SOFT:best(soft_,proposals)[0],
       PERMITTED:best(scope)[0],POLICIES:best(scope,proposals)[0],
       QUESTION:best(a,lookup(t,what=QUESTION))[0],
       PREVIOUS:best(a,lookup(t,phase=PHASE1))[0],
       BLIND:best(a,lookup(t,what=BLIND))[0],NOISE:best(a,lookup(t,what=NOISE))[0],
       RAW:best(a,lookup(t,word=THEME))[0],REWRITTEN:best(a,lookup(t,word=PHRASE))[0],
       NO_GATE:active,FORCE:open_,FORCED:open_,HIDE:active,STAMP_ONLY:active}
    euro=np.array([r['source']==EURO for r in cards(t)],bool)
    table[WITHOUT]=best(a*np.repeat(~euro,h['k'])[None],proposals)[0]
    # Same forecast date, class and intent. Keep invalid or declined counterfactuals in the denominator.
    for phase,what,word in product(EFFECTS,STYLES,INK):
        idx=candidates(t,phase,what,word)
        table['_'.join((phase,what,word))]=match(role,idx)
    assert (chosen==(table[CALENDAR]>=0)).all()
    assert (chosen==(table[SOURCE_MATCH]>=0)).all()
    assert np.all(use[table[SOURCE_MATCH][chosen]]==use[active[chosen]])
    return table,role


def execute(t,z,order,h,observation,gate=True,hide=False):
    n=len(order);k=h['k'];r=np.arange(n)
    j,c=order//k,order%k
    wanted=order>=0
    ok=wanted&observation['seen'][r,j]
    active=ok&observation['ok'][r,j]
    if hide:active[:]=False
    step=observation['shift'][r,j,c]
    value_=np.where(active,step,0.)
    if gate:
        g,f,m=h['local']
        related=m[:,order].T*value_[:,None]>EPS
        w=h['w']*related
        brier=(g[:,order].T*w).sum(1);net=(f[:,order].T*w).sum(1)
        good=(related.sum(1)>=ENOUGH)&(brier>EPS)&(net>=-EPS)
        value_=np.where(good,value_,0.)
    shift=np.zeros((n,k))
    shift[r,c]=value_
    result_=delivery(z,order,wanted,ok,shift)
    assert not np.any((result_['step']>0.)&~active[None])
    return result_


def suite(t,s):
    z=origin(t,s,PRIMARY)
    raw_=result(STUDY,t,s)
    out={a:pick(raw_,a)for a in (PRIOR,PRIMARY,'strict_agent')}
    h=score(t,z,CURRENT)
    later=score(t,z,CAUTION)
    plans,intent=all_plans(t,h)
    plans[REPLAY]=best(later['active'],lookup(t))[0]
    plans[STALE]=plans[AGENT]
    m=PLACE/s/(t+'_orders.json')
    record=dict(spec=spec(s),ids=digest(z['ids'].tolist()),roles=intent.tolist(),plans={k:v.tolist()for k,v in plans.items()})
    if m.exists():assert read(m)==record
    else:publish(m,record)
    # Present values are opened *after* the complete plan has been sealed.
    observed=future(t,s,CURRENT,MATERIAL,z)
    dates=future(t,s,CURRENT,NUMBERS,z)
    delayed=future(t,s,CAUTION,MATERIAL,z)
    for a,plan in plans.items():
        fog=a in (REPLAY,STALE)
        evidence=delayed if fog else dates if a==HIDE else observed
        out[a]=execute(t,z,plan,later if fog else h,evidence,a not in (NO_GATE,FORCED),a==STAMP_ONLY)
    for a in (FAST,CALENDAR,SOURCE_MATCH,BLIND,NOISE,RAW,REWRITTEN,PREVIOUS,POLICIES,SOFT):
        mask=plans[a]==plans[AGENT]
        for key in ('p','pred','observed','step'):
            np.testing.assert_array_equal(out[AGENT][key][:,mask],out[a][key][:,mask])
    for a in (HIDE,NO_GATE,STAMP_ONLY):
        np.testing.assert_array_equal(out[a]['request'],out[AGENT]['request'])
    return out


def spec(s):
    return dict(code=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),baseline=sha(snapshot(STUDY,s)),
        support=ENOUGH,controls=[sha(mature(q))for q in RULES],scope=sha(COVERAGE),
        rankings=[sha(located(q))for q in EFFECTS],packages=[sha(Path(m.__file__))for m in
            (value_regionindex,value_editor,value_regionalfit,value_purchases,value_trials,value_jurors)])


def run(s):
    name='offerdesk'
    freeze(name,s,spec(s),suite,False)
    files={t:sha(PLACE/s/(t+'_orders.json'))for t in TASKS}
    mark=PLACE/s/'complete.json'
    d=dict(files=files,predictions=sha(snapshot(name,s)),spec=spec(s))
    if mark.exists():assert read(mark)==d
    else:publish(mark,d)
    if s==CLOSE:review_calibration(name)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)
